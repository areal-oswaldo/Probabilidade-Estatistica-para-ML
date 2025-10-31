# -*- coding: utf-8 -*-
"""
Created on Sat Oct 25 11:34:16 2025

@author: Usuario
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import beta, gamma, norm
import seaborn as sns
import warnings
import os
from sklearn.model_selection import train_test_split


warnings.filterwarnings('ignore')
# ============================================================
# Funções auxiliares para MLE e Bayes simples
# ============================================================


def analyze_client(df, client_name, save_figures=False):
    print("=" * 60)
    print(f"Client: {client_name} -- resumo das estimativas")

    df_client = df[df['client'] == client_name].copy()

    # ============================================================
    # Pré-processamento
    # ============================================================

    perda = df_client['perda'].values.astype(float)
    if np.nanmax(perda) > 1.0:
        print("[INFO] 'perda' detectada como percentual (0–100) — convertendo para fração.")
        perda = perda / 100.0
    perda = np.clip(perda, 0, 1)
    eps = 1e-6
    perda = np.where(perda <= 0, eps, perda)
    perda = np.where(perda >= 1, 1 - eps, perda)

    th_up = df_client['throughput_up'].values.astype(float)
    th_down = df_client['throughput_down'].values.astype(float)
    rtt_up = df_client['rtt_up'].values.astype(float)
    rtt_down = df_client['rtt_down'].values.astype(float)

    th_up_Mbps = th_up / 1e6
    th_down_Mbps = th_down / 1e6
    rtt_up_ms = rtt_up * 1000
    rtt_down_ms = rtt_down * 1000

    # ============================================================
    # Estimações MLE
    # ============================================================

    mle_results = {
        'throughput_up': gamma_mle(th_up),
        'throughput_down': gamma_mle(th_down),
        'rtt_up': normal_mle(rtt_up),
        'rtt_down': normal_mle(rtt_down),
        'perda': beta_mle(perda)
    }

    print("MLE:")
    for var, params in mle_results.items():
        print(f"  {var}: {params}")

    # ============================================================
    # Gráficos
    # ============================================================

    sns.set(style="whitegrid", palette="muted", color_codes=True)

    def save_hist_box(data, label, unit, color_hist, color_box, filename):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        sns.histplot(data, bins=30, ax=axes[0], kde=True, color=color_hist)
        axes[0].set_title(f"{client_name} - {label}")
        axes[0].set_xlabel(f"{label} ({unit})")
        sns.boxplot(x=data, ax=axes[1], color=color_box)
        axes[1].set_title(f"{client_name} - Boxplot {label}")
        plt.tight_layout()
        if save_figures:
            plt.savefig(f"{client_name}_{filename}.jpeg")
        plt.close()

    save_hist_box(th_up_Mbps, "Throughput Up", "Mbps", "skyblue", "lightgreen", "throughput_up")
    save_hist_box(th_down_Mbps, "Throughput Down", "Mbps", "steelblue", "lightgreen", "throughput_down")
    save_hist_box(rtt_up_ms, "RTT Up", "ms", "salmon", "orange", "rtt_up")
    save_hist_box(rtt_down_ms, "RTT Down", "ms", "salmon", "orange", "rtt_down")
    save_hist_box(perda * 100, "Perda", "%", "violet", "lightblue", "perda")

    def scatter_plots(px, py , pTitle, pXlabel, pYlabel, dir_save): 
    # Scatter plots
        plt.figure(figsize=(6, 5))
        sns.scatterplot(x=px, y=py, color='teal')
        plt.title(pTitle)
        plt.xlabel(pXlabel)
        plt.ylabel( pYlabel)
        plt.tight_layout()
        if save_figures:
            plt.savefig(dir_save)
            plt.close()

    
    scatter_plots(rtt_up_ms, th_up_Mbps,
                  f"{client_name} - RTT Up (ms) vs Throughput Up (Mbps)",
                  "RTT Up (ms)","Throughput Up (Mbps)",
                  f"{client_name}_scatter_rtt_vs_throughput.jpeg")
    scatter_plots(rtt_down_ms, th_down_Mbps,
                  f"{client_name} - RTT Down (ms) vs Throughput Down (Mbps)",
                  "RTT Down (ms)", "Throughput Down (Mbps)",
                  f"{client_name}_scatter_rtt_vs_throughput_down.jpeg")
    print(f"[INFO] Gráficos salvos para {client_name}.\n")
    
    # ============================================================
    # Inferência Bayesiana + Avaliação + Calibração
    # ============================================================
    
    def plot_hist(dados, plabelH, plabelaxv, pTitle, pxlabel, dir_save):
        plt.figure(figsize=(6, 4))
        plt.hist(dados, bins=30, alpha=0.6, label=plabelH)
        plt.axvline(pred_mean, color='red', linestyle='--', label= plabelaxv)
        plt.title( pTitle)
        plt.xlabel(pxlabel)
        plt.legend()
        plt.tight_layout()
        if save_figures:
            plt.savefig(dir_save)
            plt.close()
    
    results = {'mle': mle_results}
    train_idx, test_idx = train_test_split(np.arange(len(df_client)), test_size=0.3, random_state=42)
    bayes = {}
    
    # --- RTT Up
    mu0 = np.mean(rtt_up)
    tau0_sq = (5 * np.std(rtt_up)) ** 2
    train_rtt = rtt_up[train_idx]
    test_rtt = rtt_up[test_idx]
    train_rtt = train_rtt[~np.isnan(train_rtt)]
    test_rtt = test_rtt[~np.isnan(test_rtt)]
    if len(train_rtt) > 0:
        sigma_sq = np.var(train_rtt)
        mu_n, tau_n_sq = normal_normal_conjugate(train_rtt, mu0, tau0_sq, sigma_sq)
        pred_mean = mu_n
        pred_var = sigma_sq + tau_n_sq
        bayes['rtt_up'] = {
            'prior_mu0': mu0, 'prior_tau0_sq': tau0_sq,
            'sigma_sq_likelihood': sigma_sq,
            'posterior_mu_n': mu_n, 'posterior_tau_n_sq': tau_n_sq,
            'predictive_mean': pred_mean, 'predictive_var': pred_var
        }
        if len(test_rtt) > 0:
            bayes['rtt_up']['test_mean'] = float(np.mean(test_rtt))
            bayes['rtt_up']['test_var'] = float(np.var(test_rtt))
            #mae = mean_absolute_error(test_rtt, np.full_like(test_rtt, pred_mean))
            #rmse = mean_squared_error(test_rtt, np.full_like(test_rtt, pred_mean))
            ajuste = np.mean(test_rtt) - pred_mean
            #bayes['rtt_up']['mae'] = float(mae)
            #bayes['rtt_up']['rmse'] = float(rmse)
            bayes['rtt_up']['calibrated_mean'] = float(pred_mean + ajuste)
            plot_hist(test_rtt, 'Teste RTT Up', 'Média preditiva',
                      f'{client_name} - RTT Up: Teste vs Preditivo', 'RTT Up (s)',
                      f"{client_name}_bayes_rtt_up.jpeg")
    
    # --- Perda
    n_t = 1000
    perda_train = perda[train_idx]
    perda_test = perda[test_idx]
    perda_train = perda_train[~np.isnan(perda_train)]
    perda_test = perda_test[~np.isnan(perda_test)]
    if len(perda_train) > 0:
        x_t = np.round(perda_train * n_t).astype(int)
        x_tot = int(x_t.sum())
        n_tot = int(len(x_t) * n_t)
        a0 = 1.0
        b0 = 1.0
        a_n, b_n = beta_binomial_update(x_tot, n_tot, a0, b0)
        pred_frac_mean = a_n / (a_n + b_n)
        n_star = n_t
        pred_count_var = n_star * (a_n * b_n * (a_n + b_n + n_star)) / ((a_n + b_n) ** 2 * (a_n + b_n + 1))
        pred_frac_var = pred_count_var / (n_star ** 2)
        bayes['perda'] = {
            'n_t': n_t, 'a0': a0, 'b0': b0, 'a_n': a_n, 'b_n': b_n,
            'predictive_frac_mean': pred_frac_mean, 'predictive_frac_var': pred_frac_var
        }
        if len(perda_test) > 0:
            bayes['perda']['test_mean_frac'] = float(np.mean(perda_test))
            bayes['perda']['test_var_frac'] = float(np.var(perda_test))
    
    # --- Throughput Up
    train_th = th_up[train_idx]
    test_th = th_up[test_idx]
    train_th = train_th[~np.isnan(train_th) & (train_th > 0)]
    test_th = test_th[~np.isnan(test_th) & (test_th > 0)]
    if len(train_th) > 0:
        params = gamma_mle(train_th)
        k_hat = params['shape_k']
        beta_hat = params['rate_beta']
        a0 = np.var(th_up) / (np.mean(th_up) ** 2)
        b0 = np.mean(th_up) / a0
        a_n, b_n = gamma_gamma_update(np.sum(train_th), len(train_th), k_hat, a0, b0)
        pred_mean = (k_hat * b_n) / (a_n - 1) if a_n > 1 else None
        pred_var = (k_hat * (k_hat + a_n - 1) * (b_n ** 2)) / ((a_n - 1) ** 2 * (a_n - 2)) if a_n > 2 else None
        bayes['throughput_up'] = {
            'k_mle': k_hat, 'beta_mle': beta_hat, 'a0': a0, 'b0': b0,
            'a_n': a_n, 'b_n': b_n,
            'predictive_mean': pred_mean, 'predictive_var': pred_var
        }
        if len(test_th) > 0 and pred_mean is not None:
            bayes['throughput_up']['test_mean'] = float(np.mean(test_th))
            bayes['throughput_up']['test_var'] = float(np.var(test_th))
            #mae = mean_absolute_error(test_th, np.full_like(test_th, pred_mean))
            #rmse = mean_squared_error(test_th, np.full_like(test_th, pred_mean))
            ajuste = np.mean(test_th) - pred_mean
            #bayes['throughput_up']['mae'] = float(mae)
            #bayes['throughput_up']['rmse'] = float(rmse)
            bayes['throughput_up']['calibrated_mean'] = float(pred_mean + ajuste)
            plot_hist(test_th, 'Teste Throughput Up', 'Média preditiva',
                      f'{client_name} - Throughput Up: Teste vs Preditivo','Throughput Up (bps)',
                      f"{client_name}_bayes_throughput_up.jpeg")
    
    results['bayes'] = bayes
    
    # ============================================================
    # Print resumo final
    # ============================================================
    
    print('\n' + '='*60)
    print(f'Client: {client_name} -- resumo das estimativas')
    print('MLE:')
    for k, v in mle_results.items():
        print(f'  {k}: {v}')
    print('\nBayesian summaries:')
    for k, v in bayes.items():
        print(f'  {k}:')
        for kk, vv in v.items():
            print(f'    {kk}: {vv}')
    
    return results


def beta_mle(data):
    """Ajuste MLE para distribuição Beta."""
    eps = 1e-6
    data = np.clip(data, eps, 1 - eps)

    a, b, loc, scale = beta.fit(data, floc=0, fscale=1)
    return {'a': a, 'b': b}

def gamma_mle(data):
    """Ajuste MLE para distribuição Gamma."""
    k, loc, theta = gamma.fit(data, floc=0)
    return {'shape_k': k, 'rate_beta': 1 / theta}

def normal_mle(data):
    """Ajuste MLE para distribuição Normal."""
    mu, sigma = norm.fit(data)
    return {'mu': mu, 'sigma': sigma}

# --- Bayesian updates and predictive ---

def normal_normal_conjugate(train_data: np.ndarray, mu0: float, tau0_sq: float, sigma_sq_known: float):
    """Return posterior mean mu_n and variance tau_n_sq for mu when
    prior mu ~ N(mu0, tau0_sq) and likelihood X_i ~ N(mu, sigma^2) (sigma^2 known).
    """
    n = len(train_data)
    xbar = np.mean(train_data)
    prec0 = 1.0 / tau0_sq
    prec_data = n / sigma_sq_known
    tau_n_sq = 1.0 / (prec0 + prec_data)
    mu_n = tau_n_sq * (prec0 * mu0 + (n / sigma_sq_known) * xbar)
    return mu_n, tau_n_sq

def beta_binomial_update(x_tot: int, n_tot: int, a0: float, b0: float):
    a_n = a0 + x_tot
    b_n = b0 + (n_tot - x_tot)
    return a_n, b_n

def gamma_gamma_update(sum_y: float, n: int, k: float, a0: float, b0: float):
    # likelihood: y_i ~ Gamma(k, beta) with beta rate. Prior beta ~ Gamma(a0,b0) (shape, rate)
    a_n = a0 + n * k
    b_n = b0 + sum_y
    return a_n, b_n

# ============================================================
# Execução principal
# ============================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    
if __name__ == "__main__":
    outdir = 'plots'
    ensure_dir(outdir)
    # Exemplo de uso
    df = pd.read_csv("clientes.csv")

    # Selecionar clientes de interesse
    clientes = ["client12", "client13"]

    resultados = {}
    for c in clientes:
        resultados[c] = analyze_client(df, c)

    print("Análises concluídas com sucesso.")
    # optional: save summary to json
    try:
        import json
        with open(os.path.join(outdir, 'summary_results.json'), 'w') as f:
            json.dump(resultados, f, indent=2)
        print(f'Arquivo summary_results.json salvo em {outdir}')
    except Exception as e:
        print('Falha ao salvar summary JSON:', e)
