import pandas as pd
import numpy as np
import os
import warnings  # ← NOVO
from sklearn.exceptions import ConvergenceWarning  # ← NOVO
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import json
from datetime import datetime

# SUPRIMIR AVISOS DE CONVERGÊNCIA (OPCIONAL)
warnings.filterwarnings('ignore', category=ConvergenceWarning)

class ModelTrainer:
    """Classe para treinamento e avaliação de modelos"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
    def inicializar_modelos(self):
        """Cria dicionário de modelos para testar"""
        self.models = {
            'Linear Regression': LinearRegression(),
            'Ridge': Ridge(alpha=1.0),
            'Lasso': Lasso(alpha=1.0, max_iter=10000),  # ← CORRIGIDO: mais iterações
            'Random Forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        }
        return self.models
    
    def treinar_avaliar_modelo(self, nome, model, X_train, X_test, y_train, y_test):
        """Treina e avalia um modelo específico"""
        print(f"\n{'='*60}")
        print(f"Treinando: {nome}")
        print(f"{'='*60}")
        
        # Treinar
        model.fit(X_train, y_train)
        
        # Predições
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Métricas de treino
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        train_r2 = r2_score(y_train, y_pred_train)
        train_mae = mean_absolute_error(y_train, y_pred_train)
        
        # Métricas de teste
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        test_r2 = r2_score(y_test, y_pred_test)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        
        # Cross-validation (SEM n_jobs para evitar problemas no Windows)
        cv_scores = cross_val_score(model, X_train, y_train, 
                                   cv=5, scoring='r2')  # ← REMOVIDO n_jobs=-1
        
        resultados = {
            'train_rmse': train_rmse,
            'train_r2': train_r2,
            'train_mae': train_mae,
            'test_rmse': test_rmse,
            'test_r2': test_r2,
            'test_mae': test_mae,
            'cv_r2_mean': cv_scores.mean(),
            'cv_r2_std': cv_scores.std(),
            'overfit_score': train_r2 - test_r2
        }
        
        # Printar resultados
        print(f"TREINO  -> RMSE: R${train_rmse:,.2f} | R²: {train_r2:.4f} | MAE: R${train_mae:,.2f}")
        print(f"TESTE   -> RMSE: R${test_rmse:,.2f} | R²: {test_r2:.4f} | MAE: R${test_mae:,.2f}")
        print(f"CV (5-fold) -> R² médio: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        print(f"Overfit: {resultados['overfit_score']:.4f}")
        
        return model, resultados
    
    def treinar_todos_modelos(self, X_train, X_test, y_train, y_test):
        """Treina todos os modelos e compara"""
        self.inicializar_modelos()
        self.results = {}
        
        for nome, model in self.models.items():
            trained_model, metrics = self.treinar_avaliar_modelo(
                nome, model, X_train, X_test, y_train, y_test
            )
            self.results[nome] = metrics
            self.models[nome] = trained_model
        
        # Selecionar melhor modelo
        self.selecionar_melhor_modelo()
        
        return self.results
    
    def selecionar_melhor_modelo(self):
        """Seleciona o melhor modelo baseado em R² de teste"""
        best_score = -float('inf')
        
        for nome, metrics in self.results.items():
            # Critério: melhor R² de teste com menor overfit
            score = metrics['test_r2'] - (0.1 * metrics['overfit_score'])
            
            if score > best_score:
                best_score = score
                self.best_model_name = nome
                self.best_model = self.models[nome]
        
        print(f"\n{'='*60}")
        print(f"🏆 MELHOR MODELO: {self.best_model_name}")
        print(f"{'='*60}")
        print(f"R² Teste: {self.results[self.best_model_name]['test_r2']:.4f}")
        print(f"RMSE Teste: R${self.results[self.best_model_name]['test_rmse']:,.2f}")
        
        return self.best_model_name, self.best_model
    
    def salvar_modelo(self, path='models/'):
        """Salva o melhor modelo"""
        if self.best_model is None:
            raise ValueError("Nenhum modelo treinado!")
        
        # Salvar modelo
        joblib.dump(self.best_model, f'{path}best_model.pkl')
        
        # Salvar metadados
        metadata = {
            'model_name': self.best_model_name,
            'metrics': self.results[self.best_model_name],
            'timestamp': datetime.now().isoformat(),
            'all_results': {k: {mk: float(mv) for mk, mv in v.items()} 
                          for k, v in self.results.items()}
        }
        
        with open(f'{path}model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=4)
        
        print(f"\n✅ Modelo salvo em: {path}best_model.pkl")
        print(f"✅ Metadados salvos em: {path}model_metadata.json")
    
    def carregar_modelo(self, path='models/'):
        """Carrega modelo salvo"""
        self.best_model = joblib.load(f'{path}best_model.pkl')
        
        with open(f'{path}model_metadata.json', 'r') as f:
            metadata = json.load(f)
            self.best_model_name = metadata['model_name']
            self.results = metadata['all_results']
        
        print(f"Modelo carregado: {self.best_model_name}")
        return self.best_model

if __name__ == '__main__':
    # CORREÇÃO: Obter o diretório raiz do projeto
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # Caminhos completos
    X_path = os.path.join(project_root, 'data', 'processed', 'X_features.csv')
    y_path = os.path.join(project_root, 'data', 'processed', 'y_target.csv')
    models_path = os.path.join(project_root, 'models') + os.sep
    
    print("=" * 60)
    print("🤖 TREINAMENTO DE MODELOS DE MACHINE LEARNING")
    print("=" * 60)
    print(f"\n📁 Carregando features de: {X_path}")
    print(f"📁 Carregando target de: {y_path}\n")
    
    # Carregar dados processados
    X = pd.read_csv(X_path)
    y = pd.read_csv(y_path).values.ravel()
    
    print(f"✅ Dados carregados com sucesso!")
    print(f"📊 Shape de X: {X.shape}")
    print(f"📊 Shape de y: {y.shape}")
    
    # Split treino/teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\n{'='*60}")
    print("📊 DIVISÃO TREINO/TESTE")
    print(f"{'='*60}")
    print(f"Dados de treino: {X_train.shape[0]} amostras ({X_train.shape[0]/len(X)*100:.0f}%)")
    print(f"Dados de teste:  {X_test.shape[0]} amostras ({X_test.shape[0]/len(X)*100:.0f}%)")
    
    print(f"\n{'='*60}")
    print("🎯 INICIANDO TREINAMENTO DOS 5 MODELOS")
    print(f"{'='*60}")
    print("⚠️  Nota: Processamento sequencial para compatibilidade com Windows")
    
    # Treinar modelos
    trainer = ModelTrainer()
    results = trainer.treinar_todos_modelos(X_train, X_test, y_train, y_test)
    
    print(f"\n{'='*60}")
    print("📊 RESUMO COMPARATIVO DOS MODELOS")
    print(f"{'='*60}")
    print(f"\n{'Modelo':<20} {'R² Teste':<12} {'RMSE Teste':<15} {'Overfit':<10}")
    print("-" * 60)
    
    for nome, metrics in results.items():
        print(f"{nome:<20} {metrics['test_r2']:<12.4f} R${metrics['test_rmse']:<14,.2f} {metrics['overfit_score']:<10.4f}")
    
    # Salvar melhor modelo
    print(f"\n{'='*60}")
    print("💾 SALVANDO MELHOR MODELO")
    print(f"{'='*60}")
    trainer.salvar_modelo(path=models_path)
    
    print("\n" + "=" * 60)
    print("✅ TREINAMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 60)
    print(f"\n🎯 Próximos passos:")
    print("  1. Verifique os arquivos gerados em: models/")
    print("  2. Modelo pronto para usar na API!")
    print("  3. Execute: python run_api.py")
