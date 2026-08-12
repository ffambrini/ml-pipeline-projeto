import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

class FeatureEngineer:
    """Classe para processamento de features"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        
    def criar_features(self, df):
        """Cria novas features derivadas"""
        df = df.copy()
        
        # Features derivadas
        df['area_por_quarto'] = df['area_m2'] / (df['quartos'] + 1)
        df['total_comodos'] = df['quartos'] + df['banheiros']
        df['densidade'] = df['total_comodos'] / df['area_m2']
        df['tem_garagem'] = (df['vagas_garagem'] > 0).astype(int)
        df['imovel_novo'] = (df['idade_anos'] < 5).astype(int)
        df['imovel_velho'] = (df['idade_anos'] > 30).astype(int)
        
        # Interações
        df['area_x_localizacao'] = df['area_m2'] * df['localizacao'].map({
            'centro': 3, 'bairro': 2, 'periferia': 1
        })
        
        return df
    
    def processar_dados(self, df, treino=True):
        """Pipeline completo de processamento"""
        df = df.copy()
        
        # Criar features
        df = self.criar_features(df)
        
        # Encoding de variáveis categóricas
        if treino:
            df['localizacao_encoded'] = self.label_encoder.fit_transform(df['localizacao'])
        else:
            df['localizacao_encoded'] = self.label_encoder.transform(df['localizacao'])
        
        # Separar features e target
        feature_cols = ['area_m2', 'quartos', 'banheiros', 'vagas_garagem', 
                       'idade_anos', 'localizacao_encoded', 'area_por_quarto',
                       'total_comodos', 'densidade', 'tem_garagem', 
                       'imovel_novo', 'imovel_velho', 'area_x_localizacao']
        
        X = df[feature_cols]
        
        # Normalização
        if treino:
            X_scaled = self.scaler.fit_transform(X)
            self.feature_names = feature_cols
        else:
            X_scaled = self.scaler.transform(X)
        
        X_processed = pd.DataFrame(X_scaled, columns=feature_cols, index=df.index)
        
        if 'preco' in df.columns:
            y = df['preco']
            return X_processed, y
        else:
            return X_processed
    
    def salvar_preprocessadores(self, path='models/'):
        """Salva scaler e encoder"""
        joblib.dump(self.scaler, f'{path}scaler.pkl')
        joblib.dump(self.label_encoder, f'{path}label_encoder.pkl')
        joblib.dump(self.feature_names, f'{path}feature_names.pkl')
        print("Preprocessadores salvos com sucesso!")
    
    def carregar_preprocessadores(self, path='models/'):
        """Carrega scaler e encoder"""
        self.scaler = joblib.load(f'{path}scaler.pkl')
        self.label_encoder = joblib.load(f'{path}label_encoder.pkl')
        self.feature_names = joblib.load(f'{path}feature_names.pkl')
        print("Preprocessadores carregados!")

if __name__ == '__main__':
    # CORREÇÃO: Obter o diretório raiz do projeto
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # Caminhos completos
    input_path = os.path.join(project_root, 'data', 'raw', 'imoveis.csv')
    output_X_path = os.path.join(project_root, 'data', 'processed', 'X_features.csv')
    output_y_path = os.path.join(project_root, 'data', 'processed', 'y_target.csv')
    models_path = os.path.join(project_root, 'models') + os.sep
    
    # Criar diretórios se não existirem
    os.makedirs(os.path.join(project_root, 'data', 'processed'), exist_ok=True)
    os.makedirs(os.path.join(project_root, 'models'), exist_ok=True)
    
    print("=" * 60)
    print("🔧 PROCESSAMENTO DE FEATURES")
    print("=" * 60)
    print(f"\n📁 Carregando dados de: {input_path}\n")
    
    # Carregar dados
    df = pd.read_csv(input_path)
    print(f"✅ Dataset carregado: {df.shape[0]} registros, {df.shape[1]} colunas\n")
    
    # ← ESTAS LINHAS ESTAVAM FALTANDO!
    # Processar
    print("🔄 Criando features derivadas...")
    fe = FeatureEngineer()  # ← CRIAR OBJETO
    X, y = fe.processar_dados(df, treino=True)  # ← PROCESSAR DADOS
    
    print("=" * 60)
    print("📊 FEATURES PROCESSADAS")
    print("=" * 60)
    print("\nPrimeiras 5 linhas:")
    print(X.head())
    print(f"\n📐 Shape das features: {X.shape}")
    print(f"📐 Shape do target: {y.shape}")
    
    print("\n" + "=" * 60)
    print("💾 SALVANDO DADOS PROCESSADOS")
    print("=" * 60)
    
    # Salvar dados processados
    X.to_csv(output_X_path, index=False)
    print(f"✅ Features salvas em: {output_X_path}")
    
    y.to_csv(output_y_path, index=False)
    print(f"✅ Target salvo em: {output_y_path}")
    
    # Salvar preprocessadores
    fe.salvar_preprocessadores(path=models_path)
    print(f"✅ Preprocessadores salvos em: {models_path}")
    
    print("\n" + "=" * 60)
    print("🎯 RESUMO DAS FEATURES CRIADAS")
    print("=" * 60)
    print("\nFeatures originais (5):")
    print("  - area_m2")
    print("  - quartos")
    print("  - banheiros")
    print("  - vagas_garagem")
    print("  - idade_anos")
    
    print("\nFeatures categóricas encodadas (1):")
    print("  - localizacao_encoded")
    
    print("\nFeatures derivadas criadas (7):")
    print("  - area_por_quarto (área dividida por quartos)")
    print("  - total_comodos (quartos + banheiros)")
    print("  - densidade (cômodos por m²)")
    print("  - tem_garagem (dummy: 0 ou 1)")
    print("  - imovel_novo (dummy: idade < 5 anos)")
    print("  - imovel_velho (dummy: idade > 30 anos)")
    print("  - area_x_localizacao (interação área × localização)")
    
    print(f"\n📊 Total de features: {X.shape[1]}")
    
    print("\n" + "=" * 60)
    print("✅ PROCESSAMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 60)
