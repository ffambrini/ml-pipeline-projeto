import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Configurações de estilo
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Carrega os dados
df = pd.read_csv('imoveis.csv')

# Remove espaços em branco dos nomes das colunas
df.columns = df.columns.str.strip()

# Cria uma figura com múltiplos subplots
fig = plt.figure(figsize=(20, 12))
fig.suptitle('Dashboard de Análise de Imóveis', fontsize=24, fontweight='bold', y=0.995)

# 1. Estatísticas Resumidas (texto)
ax1 = plt.subplot(3, 3, 1)
ax1.axis('off')
stats_text = f"""
ESTATÍSTICAS GERAIS

Total de Imóveis: {len(df):,}

Preço Médio: R$ {df['preco'].mean():,.2f}
Preço Mediano: R$ {df['preco'].median():,.2f}
Preço Mínimo: R$ {df['preco'].min():,.2f}
Preço Máximo: R$ {df['preco'].max():,.2f}

Área Média: {df['area_m2'].mean():.1f} m²
Quartos Médio: {df['quartos'].mean():.1f}
Banheiros Médio: {df['banheiros'].mean():.1f}
Idade Média: {df['idade_anos'].mean():.1f} anos
"""
ax1.text(0.1, 0.9, stats_text, fontsize=11, verticalalignment='top', 
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 2. Distribuição de Preços (Histograma)
ax2 = plt.subplot(3, 3, 2)
ax2.hist(df['preco'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
ax2.set_xlabel('Preço (R$)', fontsize=10)
ax2.set_ylabel('Frequência', fontsize=10)
ax2.set_title('Distribuição de Preços', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)

# 3. Boxplot de Preços
ax3 = plt.subplot(3, 3, 3)
ax3.boxplot(df['preco'], vert=True, patch_artist=True,
            boxprops=dict(facecolor='lightblue', alpha=0.7))
ax3.set_ylabel('Preço (R$)', fontsize=10)
ax3.set_title('Boxplot de Preços', fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')

# 4. Área vs Preço (Scatter)
ax4 = plt.subplot(3, 3, 4)
scatter = ax4.scatter(df['area_m2'], df['preco'], alpha=0.5, c=df['quartos'], 
                      cmap='viridis', s=50)
ax4.set_xlabel('Área (m²)', fontsize=10)
ax4.set_ylabel('Preço (R$)', fontsize=10)
ax4.set_title('Área vs Preço (colorido por quartos)', fontsize=12, fontweight='bold')
plt.colorbar(scatter, ax=ax4, label='Quartos')
ax4.grid(True, alpha=0.3)

# 5. Distribuição por Quartos
ax5 = plt.subplot(3, 3, 5)
quartos_counts = df['quartos'].value_counts().sort_index()
colors = sns.color_palette("Set2", len(quartos_counts))
ax5.bar(quartos_counts.index, quartos_counts.values, color=colors, edgecolor='black')
ax5.set_xlabel('Número de Quartos', fontsize=10)
ax5.set_ylabel('Quantidade', fontsize=10)
ax5.set_title('Distribuição por Quartos', fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3, axis='y')

# 6. Preço Médio por Localização
ax6 = plt.subplot(3, 3, 6)
preco_por_loc = df.groupby('localizacao')['preco'].mean().sort_values(ascending=True)
ax6.barh(preco_por_loc.index, preco_por_loc.values, color='coral', edgecolor='black')
ax6.set_xlabel('Preço Médio (R$)', fontsize=10)
ax6.set_title('Preço Médio por Localização', fontsize=12, fontweight='bold')
ax6.grid(True, alpha=0.3, axis='x')

# 7. Distribuição de Vagas de Garagem
ax7 = plt.subplot(3, 3, 7)
vagas_counts = df['vagas_garagem'].value_counts().sort_index()
colors_vagas = sns.color_palette("Pastel1", len(vagas_counts))
wedges, texts, autotexts = ax7.pie(vagas_counts.values, labels=vagas_counts.index, 
                                     autopct='%1.1f%%', colors=colors_vagas, startangle=90)
ax7.set_title('Distribuição de Vagas de Garagem', fontsize=12, fontweight='bold')
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')

# 8. Idade dos Imóveis
ax8 = plt.subplot(3, 3, 8)
ax8.hist(df['idade_anos'], bins=20, color='lightgreen', edgecolor='black', alpha=0.7)
ax8.set_xlabel('Idade (anos)', fontsize=10)
ax8.set_ylabel('Frequência', fontsize=10)
ax8.set_title('Distribuição da Idade dos Imóveis', fontsize=12, fontweight='bold')
ax8.grid(True, alpha=0.3)

# 9. Heatmap de Correlação
ax9 = plt.subplot(3, 3, 9)
# Seleciona apenas colunas numéricas
numeric_cols = ['area_m2', 'quartos', 'banheiros', 'vagas_garagem', 'idade_anos', 'preco']
correlation = df[numeric_cols].corr()
sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', 
            square=True, ax=ax9, cbar_kws={"shrink": 0.8})
ax9.set_title('Matriz de Correlação', fontsize=12, fontweight='bold')

# Ajusta o layout
plt.tight_layout()

# Salva o dashboard como imagem
plt.savefig('dashboard_imoveis.png', dpi=300, bbox_inches='tight')
print("✅ Dashboard salvo como 'dashboard_imoveis.png'")

# Exibe o dashboard
plt.show()

# Estatísticas adicionais no console
print("\n" + "="*60)
print("ANÁLISE DETALHADA DOS IMÓVEIS")
print("="*60)
print(f"\n📊 Total de registros: {len(df)}")
print(f"\n💰 PREÇOS:")
print(f"   Média: R$ {df['preco'].mean():,.2f}")
print(f"   Mediana: R$ {df['preco'].median():,.2f}")
print(f"   Desvio Padrão: R$ {df['preco'].std():,.2f}")
print(f"\n📐 ÁREA:")
print(f"   Média: {df['area_m2'].mean():.2f} m²")
print(f"   Mediana: {df['area_m2'].median():.2f} m²")
print(f"\n🛏️ QUARTOS:")
print(df['quartos'].value_counts().sort_index())
print(f"\n📍 LOCALIZAÇÕES:")
print(df['localizacao'].value_counts())
print(f"\n🚗 VAGAS DE GARAGEM:")
print(df['vagas_garagem'].value_counts().sort_index())
print("\n" + "="*60)