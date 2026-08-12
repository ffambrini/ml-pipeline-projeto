from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware  # ← NOVO
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
from contextlib import asynccontextmanager
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import json
import os

# Variáveis globais para artefatos
MODEL = None
SCALER = None
LABEL_ENCODER = None
FEATURE_NAMES = None
METADATA = None

def carregar_artefatos():
    """Carrega modelo e preprocessadores"""
    global MODEL, SCALER, LABEL_ENCODER, FEATURE_NAMES, METADATA
    
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        models_dir = os.path.join(project_root, 'models')
        
        MODEL = joblib.load(os.path.join(models_dir, 'best_model.pkl'))
        SCALER = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        LABEL_ENCODER = joblib.load(os.path.join(models_dir, 'label_encoder.pkl'))
        FEATURE_NAMES = joblib.load(os.path.join(models_dir, 'feature_names.pkl'))
        
        with open(os.path.join(models_dir, 'model_metadata.json'), 'r') as f:
            METADATA = json.load(f)
        
        print("✅ Modelo e preprocessadores carregados com sucesso!")
        return True
    except Exception as e:
        print(f"❌ Erro ao carregar artefatos: {e}")
        return False

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gerencia ciclo de vida da aplicação"""
    print("🚀 Iniciando API...")
    sucesso = carregar_artefatos()
    if not sucesso:
        print("⚠️ Aviso: Modelo não carregado. API pode não funcionar corretamente.")
    yield
    print("👋 Encerrando API...")

# Inicializar FastAPI com lifespan
app = FastAPI(
    title="API de Predição de Preços de Imóveis",
    description="API para predição de preços usando Machine Learning",
    version="1.0.0",
    lifespan=lifespan
)

# ← ADICIONAR CORS AQUI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Em produção, especifique domínios: ["https://seusite.com"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Schemas Pydantic
class ImovelInput(BaseModel):
    """Schema de entrada para predição"""
    area_m2: float = Field(..., gt=0, description="Área em metros quadrados")
    quartos: int = Field(..., ge=1, le=10, description="Número de quartos")
    banheiros: int = Field(..., ge=1, le=10, description="Número de banheiros")
    vagas_garagem: int = Field(..., ge=0, le=10, description="Vagas de garagem")
    idade_anos: int = Field(..., ge=0, le=100, description="Idade do imóvel em anos")
    localizacao: str = Field(..., description="Localização: centro, bairro ou periferia")
    
    # CORREÇÃO: Usar field_validator do Pydantic V2
    @field_validator('localizacao')
    @classmethod
    def validar_localizacao(cls, v: str) -> str:
        localizacoes_validas = ['centro', 'bairro', 'periferia']
        if v.lower() not in localizacoes_validas:
            raise ValueError(f'Localização deve ser uma de: {localizacoes_validas}')
        return v.lower()
    
    # CORREÇÃO: Usar model_config ao invés de class Config
    model_config = {
        "json_schema_extra": {  # ← MUDADO de schema_extra
            "examples": [{  # ← MUDADO de example para examples (lista)
                "area_m2": 120.5,
                "quartos": 3,
                "banheiros": 2,
                "vagas_garagem": 2,
                "idade_anos": 5,
                "localizacao": "bairro"
            }]
        }
    }

class PredicaoOutput(BaseModel):
    """Schema de saída da predição"""
    preco_predito: float = Field(..., description="Preço predito em reais")
    preco_formatado: str = Field(..., description="Preço formatado")
    confianca: str = Field(..., description="Nível de confiança")
    imovel_input: dict = Field(..., description="Dados do imóvel")
    timestamp: str = Field(..., description="Timestamp da predição")
    modelo_usado: str = Field(..., description="Nome do modelo")

class PredicaoLoteOutput(BaseModel):
    """Schema para predições em lote"""
    total_predicoes: int
    predicoes: List[PredicaoOutput]
    tempo_processamento: float

class HealthCheck(BaseModel):
    """Health check da API"""
    status: str
    modelo_carregado: bool
    modelo_nome: Optional[str]
    timestamp: str

# Feature Engineering (mesma lógica do processamento)
def criar_features(df):
    """Cria features derivadas"""
    df = df.copy()
    
    df['area_por_quarto'] = df['area_m2'] / (df['quartos'] + 1)
    df['total_comodos'] = df['quartos'] + df['banheiros']
    df['densidade'] = df['total_comodos'] / df['area_m2']
    df['tem_garagem'] = (df['vagas_garagem'] > 0).astype(int)
    df['imovel_novo'] = (df['idade_anos'] < 5).astype(int)
    df['imovel_velho'] = (df['idade_anos'] > 30).astype(int)
    
    df['area_x_localizacao'] = df['area_m2'] * df['localizacao'].map({
        'centro': 3, 'bairro': 2, 'periferia': 1
    })
    
    return df

def processar_input(imovel: ImovelInput):
    """Processa input e retorna features prontas para predição"""
    # Converter para DataFrame
    df = pd.DataFrame([imovel.model_dump()])  # ← MUDADO de .dict() para .model_dump()
    
    # Criar features
    df = criar_features(df)
    
    # Encoding
    df['localizacao_encoded'] = LABEL_ENCODER.transform(df['localizacao'])
    
    # Selecionar features na ordem correta
    X = df[FEATURE_NAMES]
    
    # Escalar
    X_scaled = SCALER.transform(X)
    
    return X_scaled

def calcular_confianca(preco):
    """Calcula nível de confiança baseado no preço"""
    if preco < 200000:
        return "Alta"
    elif preco < 800000:
        return "Média"
    else:
        return "Baixa (extrapolação)"

# ENDPOINTS

@app.get("/", tags=["Root"])
async def root():
    """Endpoint raiz com informações da API"""
    return {
        "mensagem": "API de Predição de Preços de Imóveis",
        "versao": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predicao": "/predict",
            "predicao_lote": "/predict-batch",
            "info_modelo": "/model-info",
            "documentacao": "/docs"
        }
    }

@app.get("/health", response_model=HealthCheck, tags=["Monitoring"])
async def health_check():
    """Verifica saúde da API"""
    return HealthCheck(
        status="ok" if MODEL is not None else "warning",
        modelo_carregado=MODEL is not None,
        modelo_nome=METADATA.get('model_name') if METADATA else None,
        timestamp=datetime.now().isoformat()
    )

@app.get("/model-info", tags=["Model"])
async def model_info():
    """Retorna informações sobre o modelo"""
    if METADATA is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    
    return {
        "nome_modelo": METADATA['model_name'],
        "metricas": METADATA['metrics'],
        "data_treinamento": METADATA['timestamp'],
        "features_usadas": FEATURE_NAMES
    }

@app.post("/predict", response_model=PredicaoOutput, tags=["Prediction"])
async def predict(imovel: ImovelInput):
    """
    Prediz o preço de um imóvel
    
    - **area_m2**: Área em m² (maior que 0)
    - **quartos**: Número de quartos (1-10)
    - **banheiros**: Número de banheiros (1-10)
    - **vagas_garagem**: Vagas de garagem (0-10)
    - **idade_anos**: Idade do imóvel (0-100)
    - **localizacao**: centro, bairro ou periferia
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    
    try:
        # Processar input
        X_processed = processar_input(imovel)
        
        # Fazer predição
        preco = float(MODEL.predict(X_processed)[0])
        
        # Garantir preço positivo
        preco = max(preco, 50000)
        
        # Calcular confiança
        confianca = calcular_confianca(preco)
        
        return PredicaoOutput(
            preco_predito=preco,
            preco_formatado=f"R$ {preco:,.2f}",
            confianca=confianca,
            imovel_input=imovel.model_dump(),  # ← MUDADO
            timestamp=datetime.now().isoformat(),
            modelo_usado=METADATA['model_name']
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro na predição: {str(e)}")

@app.post("/predict-batch", response_model=PredicaoLoteOutput, tags=["Prediction"])
async def predict_batch(imoveis: List[ImovelInput]):
    """Prediz preços para múltiplos imóveis"""
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    
    if len(imoveis) > 100:
        raise HTTPException(status_code=400, detail="Máximo de 100 imóveis por requisição")
    
    start_time = datetime.now()
    predicoes = []
    
    for imovel in imoveis:
        try:
            X_processed = processar_input(imovel)
            preco = float(MODEL.predict(X_processed)[0])
            preco = max(preco, 50000)
            
            predicoes.append(PredicaoOutput(
                preco_predito=preco,
                preco_formatado=f"R$ {preco:,.2f}",
                confianca=calcular_confianca(preco),
                imovel_input=imovel.model_dump(),  # ← MUDADO
                timestamp=datetime.now().isoformat(),
                modelo_usado=METADATA['model_name']
            ))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Erro processando imóvel: {str(e)}")
    
    tempo_processamento = (datetime.now() - start_time).total_seconds()
    
    return PredicaoLoteOutput(
        total_predicoes=len(predicoes),
        predicoes=predicoes,
        tempo_processamento=tempo_processamento
    )

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
