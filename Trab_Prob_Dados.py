# -*- coding: utf-8 -*-
"""
Created on Thu Oct 16 10:24:30 2025

@author: Oswaldo
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Oct 16 10:24:30 2025
@author: Oswaldo
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def custom_stats(x):
    return pd.Series({
        'count': x.count(),
        'mean': x.mean(),
        'std': x.std(),
        'min': x.min(),
        'max': x.max(),
        'median': x.median(),
        '75%': x.quantile(0.75),
        '90%': x.quantile(0.90),
        '99%': x.quantile(0.95)
    })

def format_sci_10(x):
    if isinstance(x, (int, float)) and x > 100000:
        expoente = int(np.floor(np.log10(x)))
        mantissa = x / (10 ** expoente)
        return f"{mantissa:.4f} × 10^{expoente}"
    return x

def plot_metrics(stats, metric_list, title_suffix, agrupador, colunas_desejadas):
    # Dividir clientes em dois grupos, se aplicável
    if agrupador == 'client':
        grupo1 = stats.loc[stats.index[:6]]
        grupo2 = stats.loc[stats.index[6:]]
        grupos = [(grupo1, 'grupo1'), (grupo2, 'grupo2')]
    else:
        grupos = [(stats, 'completo')]

    # Dicionário para nomes curtos nas legendas
    legendas_curta = {
        'download_throughput_bps': 'Download (bps)',
        'upload_throughput_bps': 'Upload (bps)',
        'rtt_download_sec': 'RTT Down (s)',
        'rtt_upload_sec': 'RTT Up (s)',
        'packet_loss_percent': 'Perda (%)'
    }

    # Dicionário para títulos mais amigáveis
    titulos_curto = {
        'quartis_download_throughput': 'Throughput Download',
        'metricas_download_throughput': 'Throughput Download',
        'quartis_rtt_download': 'RTT Download',
        'metricas_rtt_download': 'RTT Download',
        'quartis_upload_throughput': 'Throughput Upload',
        'metricas_upload_throughput': 'Throughput Upload',
        'quartis_rtt_upload': 'RTT Upload',
        'metricas_rtt_upload': 'RTT Upload',
        'quartis_perda_pacotes': 'Perda de Pacotes',
        'metricas_perda_pacotes': 'Perda de Pacotes'
    }

    for dados, nome in grupos:
        fig, ax = plt.subplots(figsize=(14, 4))

        # Filtra apenas as colunas desejadas
        dados_filtrados = dados.loc[:, dados.columns.get_level_values(0).isin(colunas_desejadas)]
        dados_filtrados = dados_filtrados.loc[:, dados_filtrados.columns.get_level_values(1).isin(metric_list)]

        # Verifica se há dados numéricos para plotar
        if dados_filtrados.empty:
            print(f"[AVISO] Nenhum dado numérico para plotar em: {agrupador} - {title_suffix} ({nome})")
            plt.close(fig)
            continue

        # Reorganiza os níveis do MultiIndex para facilitar o plot
        dados_filtrados = dados_filtrados.swaplevel(axis=1).sort_index(axis=1)

        # Remove colunas invisíveis (só zeros ou NaN)
        dados_filtrados = dados_filtrados.loc[:, (dados_filtrados != 0).any() & dados_filtrados.notna().any()]

        # Renomeia as métricas para legendas mais curtas
        dados_filtrados.columns = [
            (legendas_curta.get(metrica, metrica), estatistica)
            for (estatistica, metrica) in dados_filtrados.columns
        ]

        # Plota gráfico de barras agrupadas com escala log e largura ajustada
        dados_filtrados.plot(kind='bar', ax=ax, logy=True, width=0.95)

        # Aplica título curto
        titulo = titulos_curto.get(title_suffix, title_suffix)
        ax.set_title(titulo)

        ax.set_xlabel(agrupador)
        ax.set_ylabel('Valor (escala log)')
        ax.legend(title='Métrica', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(f'{agrupador}_{title_suffix}_{nome}.jpeg')
        plt.show()
        plt.close(fig)

def gerarGraficos(stats, agrupador):
    quartis = ['75%', '90%', '99%']
    outras = ['count', 'mean', 'std', 'median', 'min', 'max']

    metricas = {
        'download_throughput': ['download_throughput_bps'],
        'rtt_download': ['rtt_download_sec'],
        'upload_throughput': ['upload_throughput_bps'],
        'rtt_upload': ['rtt_upload_sec'],
        'perda_pacotes': ['packet_loss_percent']
    }

    for nome, colunas in metricas.items():
        plot_metrics(stats, quartis, f'quartis_{nome}', agrupador, colunas)
        plot_metrics(stats, outras, f'metricas_{nome}', agrupador, colunas)


def estatisticas(col_name):
    # 1. Ler o CSV
    df = pd.read_csv('ndt_tests_corrigido.csv', sep=';')
    
    # 2. Exibir número de registros
    print(f"Número total de registros: {len(df)}")
      
    # 3. Definir colunas numéricas
    cols = ['Throughput down', 'Rtt down', 
            'Throughput up', 'Rtt up', 
            'Perda'] 
    
    # 4. Exclui colunas com valores negativos
    df_filtrado = df[(df[cols] >= 0).all(axis=1)]

    # 5. Aplicar agrupamento e estatísticas
    stats = df_filtrado.groupby(col_name)[cols].apply(lambda g: g.apply(custom_stats)).unstack()

    # 6. Arredondar para 4 casas decimais
    stats = stats.round(4)

    # 7. Detectar colunas numéricas
    colunas_numericas = stats.select_dtypes(include='number').columns

    # 8. Gerar gráficos com dados numéricos
    #gerarGraficos(stats, col_name)

    # 9. Criar versão formatada para exportação
    stats_formatado = stats.copy()
    for col in colunas_numericas:
        stats_formatado[col] = stats_formatado[col].apply(format_sci_10)

    # 10. Salvar CSV com valores formatados
    stats_formatado.to_csv(col_name + '_estatisticas_avancadas.csv', sep=';')

def limpar():
    # 1. Ler o CSV
    df = pd.read_csv('ndt_tests_corrigido.csv', sep=';')
    
    # 2. Exibir número de registros
    print(f"Número total de registros: {len(df)}")
      
    # 3. Definir colunas numéricas
    cols = ['Throughput down', 'Rtt down', 
            'Throughput up', 'Rtt up', 
            'Perda'] 
    
    # 4. Exclui colunas com valores negativos
    df_filtrado = df[(df[cols] >= 0).all(axis=1)]


    # 6. Arredondar para 4 casas decimais
    df_filtrado = df_filtrado.round(4)

    # 7. Detectar colunas numéricas
    colunas_numericas = df_filtrado.select_dtypes(include='number').columns

    # 9. Criar versão formatada para exportação
    df_filtrado = df_filtrado.copy()
    
    for col in colunas_numericas:
        df_filtrado[col] = df_filtrado[col].apply(format_sci_10)

    # 10. Salvar CSV com valores formatados
    df_filtrado.to_csv( 'ndt_tests.csv', sep=';')

def dividir():

    # Carrega o CSV completo
    df = pd.read_csv("ndt_tests.csv",  sep=';')

    #print(df.columns)
    
    # Cria um arquivo para cada cliente
    for client in df["Cliente"].unique():
        df[df["Cliente"] == client].to_csv(f"ndt_{client}.csv", index=False)
    
if __name__ == "__main__":
    colC = 'Cliente'
    colS = 'Servidor'  
    estatisticas(colC)
    estatisticas(colS)
    limpar()
    dividir()