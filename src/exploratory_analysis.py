import pandas as pd
import numpy as np
import os

def analise_basica(df):
    """Análise estatística básica"""
    print("=" * 50)
    print("ANÁLISE ESTATÍSTICA DESCRITIVA")
    print("=" * 50)
    print(df.describe())
    
    print("\n" + "=" * 50)
    print("VALORES FALTANTES")
    print("=" * 50)
    print(df.isnull().sum())
    
    print("\n" + "=" * 50)
    print("DISTRIBUIÇÃO DE CATEGORIAS")
    print("=" * 50)
    print(df['localizacao'].value_counts())
    
    return df

def detectar_outliers(df, coluna):
    """Detecta outliers usando IQR"""
    Q1 = df[coluna].quantile(0.25)
    Q3 = df[coluna].quantile(0.75)
    IQR = Q3 - Q1
    
    limite_inferior = Q1 - 1.5 * IQR
    limite_superior = Q3 + 1.5 * IQR
    
    outliers = df[(df[coluna] < limite_inferior) | (df[coluna] > limite_superior)]
    
    print(f"\nOutliers em {coluna}:")
    print(f"Total: {len(outliers)} ({len(outliers)/len(df)*100:.2f}%)")
    print(f"Limites: [{limite_inferior:.2f}, {limite_superior:.2f}]")
    
    return outliers

def calcular_correlacoes(df):
    """Calcula correlações com target"""
    # Separar features numéricas
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlacoes = df[numeric_cols].corr()['preco'].sort_values(ascending=False)
    
    print("\n" + "=" * 50)
    print("CORRELAÇÕES COM PREÇO")
    print("=" * 50)
    print(correlacoes)
    
    return correlacoes

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    data_path = os.path.join(project_root, 'data', 'raw', 'imoveis.csv')
    df = pd.read_csv(data_path)
    
    # Análises
    analise_basica(df)
    detectar_outliers(df, 'preco')
    detectar_outliers(df, 'area_m2')
    calcular_correlacoes(df)
