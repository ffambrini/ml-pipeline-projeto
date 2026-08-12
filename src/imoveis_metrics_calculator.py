import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Configurações de estilo
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("🏠 ANÁLISE DE MACHINE LEARNING - DATASET DE IMÓVEIS".center(80))
print("="*80)

# =====================================================
# 1. CARREGAMENTO E PREPARAÇÃO DOS DADOS
# =====================================================

print("\n📂 Carregando dataset...")
df = pd.read_csv('imoveis.csv')

# Remove espaços em branco
df.columns = df.columns.str.strip()

print(f"✅ Dataset carregado: {len(df)} imóveis")
print(f"\nColunas: {df.columns.tolist()}")
print(f"\nPrimeiras linhas:")
print(df.head())

# Estatísticas do preço
print(f"\n💰 Estatísticas de Preço:")
print(f"   Mínimo: R$ {df['preco'].min():,.2f}")
print(f"   Máximo: R$ {df['preco'].max():,.2f}")
print(f"   Média: R$ {df['preco'].mean():,.2f}")
print(f"   Mediana: R$ {df['preco'].median():,.2f}")

# =====================================================
# 2. CRIAÇÃO DO PROBLEMA DE CLASSIFICAÇÃO
# =====================================================

print("\n" + "="*80)
print("🎯 CRIANDO PROBLEMA DE CLASSIFICAÇÃO".center(80))
print("="*80)

# Divide preços em 3 categorias: Baixo, Médio, Alto
percentil_33 = df['preco'].quantile(0.33)
percentil_66 = df['preco'].quantile(0.66)

def classificar_preco(preco):
    if preco < percentil_33:
        return 0  # Baixo
    elif preco < percentil_66:
        return 1  # Médio
    else:
        return 2  # Alto

df['categoria_preco'] = df['preco'].apply(classificar_preco)

print(f"\n📊 Categorias de Preço Criadas:")
print(f"   Baixo (0): até R$ {percentil_33:,.2f}")
print(f"   Médio (1): R$ {percentil_33:,.2f} - R$ {percentil_66:,.2f}")
print(f"   Alto  (2): acima de R$ {percentil_66:,.2f}")

print(f"\n📈 Distribuição das Categorias:")
print(df['categoria_preco'].value_counts().sort_index())

# =====================================================
# 3. PREPARAÇÃO DOS DADOS PARA TREINAMENTO
# =====================================================

print("\n" + "="*80)
print("🔧 PREPARANDO DADOS PARA MACHINE LEARNING".center(80))
print("="*80)

# One-hot encoding para localização
df_encoded = pd.get_dummies(df, columns=['localizacao'], drop_first=True)

# Features (X) e Target (y)
feature_cols = ['area_m2', 'quartos', 'banheiros', 'vagas_garagem', 'idade_anos']
feature_cols += [col for col in df_encoded.columns if col.startswith('localizacao_')]

X = df_encoded[feature_cols]
y = df_encoded['categoria_preco']

print(f"\n✅ Features selecionadas ({len(feature_cols)}):")
for i, col in enumerate(feature_cols, 1):
    print(f"   {i}. {col}")

# Split treino/teste (70/30)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\n📊 Divisão dos dados:")
print(f"   Treino: {len(X_train)} imóveis ({len(X_train)/len(X)*100:.1f}%)")
print(f"   Teste:  {len(X_test)} imóveis ({len(X_test)/len(X)*100:.1f}%)")

# Normalização
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n✅ Normalização aplicada (StandardScaler)")

# =====================================================
# 4. TREINAMENTO DO MODELO
# =====================================================

print("\n" + "="*80)
print("🤖 TREINANDO MODELO RANDOM FOREST".center(80))
print("="*80)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

print("\n⏳ Treinando modelo...")
model.fit(X_train_scaled, y_train)
print("✅ Modelo treinado com sucesso!")

# Predições
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)

# =====================================================
# 5. MÉTRICAS DE CLASSIFICAÇÃO
# =====================================================

print("\n" + "="*80)
print("📊 MÉTRICAS DE PERFORMANCE".center(80))
print("="*80)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Precision, Recall, F1-Score (macro-averaged)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')

print(f"\n📈 MÉTRICAS MACRO-AVERAGED:")
print(f"   Precision: {precision:.4f}")
print(f"   Recall:    {recall:.4f}")
print(f"   F1-Score:  {f1:.4f}")

# Classification Report detalhado
print(f"\n📋 CLASSIFICATION REPORT COMPLETO:")
print("="*80)
class_names = ['Preço Baixo', 'Preço Médio', 'Preço Alto']
print(classification_report(y_test, y_pred, target_names=class_names, digits=4))

# =====================================================
# 6. CONFUSION MATRIX
# =====================================================

print("\n" + "="*80)
print("🔍 CONFUSION MATRIX".center(80))
print("="*80)

cm = confusion_matrix(y_test, y_pred)
print(f"\n{cm}")

# Plotar Confusion Matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Quantidade'})
plt.title('Confusion Matrix - Classificação de Preços de Imóveis', 
          fontsize=14, fontweight='bold', pad=20)
plt.ylabel('Verdadeiro', fontsize=12)
plt.xlabel('Predito', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix_imoveis.png', dpi=300, bbox_inches='tight')
print("\n✅ Confusion Matrix salva como 'confusion_matrix_imoveis.png'")

# =====================================================
# 7. FEATURE IMPORTANCE
# =====================================================

print("\n" + "="*80)
print("🌟 IMPORTÂNCIA DAS FEATURES".center(80))
print("="*80)

importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

print(f"\nTop 10 features mais importantes:")
for i in range(min(10, len(feature_cols))):
    idx = indices[i]
    print(f"   {i+1}. {feature_cols[idx]:30s} : {importances[idx]:.4f}")

# Plotar Feature Importance
plt.figure(figsize=(12, 6))
top_n = min(15, len(feature_cols))
indices_top = indices[:top_n]
plt.barh(range(top_n), importances[indices_top], color='skyblue', edgecolor='black')
plt.yticks(range(top_n), [feature_cols[i] for i in indices_top])
plt.xlabel('Importância', fontsize=12)
plt.title('Top Features - Random Forest', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance_imoveis.png', dpi=300, bbox_inches='tight')
print("\n✅ Feature Importance salvo como 'feature_importance_imoveis.png'")

# =====================================================
# 8. ROC CURVE (One-vs-Rest)
# =====================================================

print("\n" + "="*80)
print("📈 ROC CURVES (One-vs-Rest)".center(80))
print("="*80)

plt.figure(figsize=(10, 8))

# ROC para cada classe
for i, class_name in enumerate(class_names):
    # Binariza: classe i vs todas as outras
    y_test_binary = (y_test == i).astype(int)
    y_proba_class = y_proba[:, i]
    
    fpr, tpr, _ = roc_curve(y_test_binary, y_proba_class)
    roc_auc = auc(fpr, tpr)
    
    plt.plot(fpr, tpr, lw=2, label=f'{class_name} (AUC = {roc_auc:.3f})')
    print(f"   {class_name:15s} - AUC: {roc_auc:.4f}")

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random (AUC = 0.500)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - Classificação Multiclasse (One-vs-Rest)', 
          fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curves_imoveis.png', dpi=300, bbox_inches='tight')
print("\n✅ ROC Curves salvas como 'roc_curves_imoveis.png'")

# =====================================================
# 9. PRECISION-RECALL CURVES
# =====================================================

print("\n" + "="*80)
print("📉 PRECISION-RECALL CURVES".center(80))
print("="*80)

plt.figure(figsize=(10, 8))

for i, class_name in enumerate(class_names):
    y_test_binary = (y_test == i).astype(int)
    y_proba_class = y_proba[:, i]
    
    precision_curve, recall_curve, _ = precision_recall_curve(y_test_binary, y_proba_class)
    avg_precision = average_precision_score(y_test_binary, y_proba_class)
    
    plt.plot(recall_curve, precision_curve, lw=2, 
             label=f'{class_name} (AP = {avg_precision:.3f})')
    print(f"   {class_name:15s} - Average Precision: {avg_precision:.4f}")

plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curves - Classificação Multiclasse', 
          fontsize=14, fontweight='bold')
plt.legend(loc="lower left", fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('precision_recall_curves_imoveis.png', dpi=300, bbox_inches='tight')
print("\n✅ Precision-Recall Curves salvas como 'precision_recall_curves_imoveis.png'")

# =====================================================
# 10. ANÁLISE DE ERROS
# =====================================================

print("\n" + "="*80)
print("🔍 ANÁLISE DE ERROS".center(80))
print("="*80)

errors = y_test != y_pred
n_errors = errors.sum()
error_rate = n_errors / len(y_test)

print(f"\n❌ Total de erros: {n_errors}/{len(y_test)} ({error_rate*100:.2f}%)")

# Análise dos erros por classe
print(f"\n📊 Erros por classe verdadeira:")
for i, class_name in enumerate(class_names):
    mask = y_test == i
    class_errors = (y_test[mask] != y_pred[mask]).sum()
    class_total = mask.sum()
    print(f"   {class_name:15s}: {class_errors}/{class_total} erros ({class_errors/class_total*100:.1f}%)")

# =====================================================
# 11. RESUMO FINAL
# =====================================================

print("\n" + "="*80)
print("📝 RESUMO FINAL".center(80))
print("="*80)

print(f"""
🎯 MODELO: Random Forest Classifier
📊 DATASET: {len(df)} imóveis
🔢 FEATURES: {len(feature_cols)} características
📈 CLASSES: 3 (Preço Baixo, Médio, Alto)

✅ MÉTRICAS PRINCIPAIS:
   • Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)
   • Precision: {precision:.4f}
   • Recall:    {recall:.4f}
   • F1-Score:  {f1:.4f}

📁 ARQUIVOS GERADOS:
   ✓ confusion_matrix_imoveis.png
   ✓ feature_importance_imoveis.png
   ✓ roc_curves_imoveis.png
   ✓ precision_recall_curves_imoveis.png

🎓 CONCLUSÃO:
   O modelo consegue classificar imóveis em faixas de preço
   com {accuracy*100:.1f}% de acurácia usando características como
   área, quartos, localização, etc.
""")

print("="*80)
print("✅ ANÁLISE COMPLETA FINALIZADA!".center(80))
print("="*80)