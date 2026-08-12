import pandas as pd
import numpy as np
import os
from datetime import datetime

def gerar_dados_imoveis(n_samples=1000):
    """Gera dataset sintético de imóveis"""
    np.random.seed(42)
    
    # Features
    area = np.random.normal(100, 30, n_samples)
    quartos = np.random.randint(1, 6, n_samples)
    banheiros = np.random.randint(1, 4, n_samples)
    garagem = np.random.randint(0, 4, n_samples)
    idade = np.random.randint(0, 50, n_samples)
    
    # Localização (3 zonas: centro, bairro, periferia)
    localizacao = np.random.choice(['centro', 'bairro', 'periferia'], n_samples)
    
    # Preço baseado em múltiplos fatores
    preco_base = 3000 * area
    preco_quartos = 50000 * quartos
    preco_banheiros = 30000 * banheiros
    preco_garagem = 25000 * garagem
    preco_idade = -1000 * idade
    
    # Bônus por localização
    bonus_loc = {'centro': 200000, 'bairro': 100000, 'periferia': 0}
    preco_localizacao = np.array([bonus_loc[loc] for loc in localizacao])
    
    # Ruído aleatório
    ruido = np.random.normal(0, 50000, n_samples)
    
    preco = (preco_base + preco_quartos + preco_banheiros + 
             preco_garagem + preco_idade + preco_localizacao + ruido)
    
    # Garantir preços positivos
    preco = np.maximum(preco, 100000)
    
    df = pd.DataFrame({
        'area_m2': area,
        'quartos': quartos,
        'banheiros': banheiros,
        'vagas_garagem': garagem,
        'idade_anos': idade,
        'localizacao': localizacao,
        'preco': preco
    })
    
    return df


if __name__ == '__main__':
    # CORREÇÃO: Obter o diretório raiz do projeto
    # Vai de src/ para ml_pipeline_projeto/
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # Caminho completo para o arquivo
    data_path = os.path.join(project_root, 'data', 'raw', 'imoveis.csv')
    
    # Gerar e salvar dados
    df = gerar_dados_imoveis(1000)
    df.to_csv(data_path, index=False)
    
    print("="*60)
    print("✅ Dataset criado com sucesso!")
    print("="*60)
    print(f"\n📁 Arquivo salvo em: {data_path}")
    print(f"📊 Total de registros: {len(df)}")
    print(f"\n{'='*60}")
    print("PRIMEIRAS 5 LINHAS:")
    print("="*60)
    print(df.head())
    print(f"\n{'='*60}")
    print(f"DIMENSÕES: {df.shape}")
    print("="*60)
    print(f"\n{'='*60}")
    print("INFORMAÇÕES DO DATASET:")
    print("="*60)
    print(df.info())
    print(f"\n{'='*60}")
    print("ESTATÍSTICAS DESCRITIVAS:")
    print("="*60)
    print(df.describe())
