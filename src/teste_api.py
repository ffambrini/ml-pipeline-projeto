import requests
import json
from pprint import pprint

BASE_URL = "http://localhost:8000"

def testar_health():
    """Testa endpoint de health check"""
    print("\n" + "="*60)
    print("TESTANDO HEALTH CHECK")
    print("="*60)
    
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    pprint(response.json())
    return response.status_code == 200

def testar_model_info():
    """Testa endpoint de informações do modelo"""
    print("\n" + "="*60)
    print("TESTANDO MODEL INFO")
    print("="*60)
    
    response = requests.get(f"{BASE_URL}/model-info")
    print(f"Status Code: {response.status_code}")
    pprint(response.json())
    return response.status_code == 200

def testar_predicao_simples():
    """Testa predição simples"""
    print("\n" + "="*60)
    print("TESTANDO PREDIÇÃO SIMPLES")
    print("="*60)
    
    # Imóvel de exemplo
    imovel = {
        "area_m2": 120.0,
        "quartos": 3,
        "banheiros": 2,
        "vagas_garagem": 2,
        "idade_anos": 5,
        "localizacao": "bairro"
    }
    
    print("\nInput:")
    pprint(imovel)
    
    response = requests.post(f"{BASE_URL}/predict", json=imovel)
    print(f"\nStatus Code: {response.status_code}")
    
    if response.status_code == 200:
        resultado = response.json()
        print("\nResultado:")
        print(f"Preço Predito: {resultado['preco_formatado']}")
        print(f"Confiança: {resultado['confianca']}")
        print(f"Modelo: {resultado['modelo_usado']}")
    else:
        print(f"Erro: {response.text}")
    
    return response.status_code == 200

def testar_predicao_lote():
    """Testa predição em lote"""
    print("\n" + "="*60)
    print("TESTANDO PREDIÇÃO EM LOTE")
    print("="*60)
    
    imoveis = [
        {
            "area_m2": 80.0,
            "quartos": 2,
            "banheiros": 1,
            "vagas_garagem": 1,
            "idade_anos": 10,
            "localizacao": "periferia"
        },
        {
            "area_m2": 150.0,
            "quartos": 4,
            "banheiros": 3,
            "vagas_garagem": 3,
            "idade_anos": 2,
            "localizacao": "centro"
        },
        {
            "area_m2": 100.0,
            "quartos": 3,
            "banheiros": 2,
            "vagas_garagem": 2,
            "idade_anos": 15,
            "localizacao": "bairro"
        }
    ]
    
    print(f"\nTestando com {len(imoveis)} imóveis...")
    
    response = requests.post(f"{BASE_URL}/predict-batch", json=imoveis)
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        resultado = response.json()
        print(f"\nTotal de predições: {resultado['total_predicoes']}")
        print(f"Tempo de processamento: {resultado['tempo_processamento']:.4f}s")
        
        print("\nResultados:")
        for i, pred in enumerate(resultado['predicoes'], 1):
            print(f"\nImóvel {i}:")
            print(f"  - Preço: {pred['preco_formatado']}")
            print(f"  - Confiança: {pred['confianca']}")
    else:
        print(f"Erro: {response.text}")
    
    return response.status_code == 200

def testar_validacao_input():
    """Testa validação de inputs inválidos"""
    print("\n" + "="*60)
    print("TESTANDO VALIDAÇÃO DE INPUTS")
    print("="*60)
    
    # Input inválido
    imovel_invalido = {
        "area_m2": -50,  # Inválido: negativo
        "quartos": 3,
        "banheiros": 2,
        "vagas_garagem": 2,
        "idade_anos": 5,
        "localizacao": "centro"
    }
    
    print("\nTestando com área negativa...")
    response = requests.post(f"{BASE_URL}/predict", json=imovel_invalido)
    print(f"Status Code: {response.status_code}")
    print(f"Esperado: 422 (Validation Error)")
    
    if response.status_code == 422:
        print("✅ Validação funcionando corretamente!")
        pprint(response.json())
    
    return response.status_code == 422

def executar_todos_testes():
    """Executa todos os testes"""
    print("\n" + "="*60)
    print("INICIANDO TESTES DA API")
    print("="*60)
    
    testes = [
        ("Health Check", testar_health),
        ("Model Info", testar_model_info),
        ("Predição Simples", testar_predicao_simples),
        ("Predição em Lote", testar_predicao_lote),
        ("Validação de Input", testar_validacao_input)
    ]
    
    resultados = []
    
    for nome, teste in testes:
        try:
            sucesso = teste()
            resultados.append((nome, sucesso))
        except Exception as e:
            print(f"\n❌ Erro no teste '{nome}': {e}")
            resultados.append((nome, False))
    
    # Resumo
    print("\n" + "="*60)
    print("RESUMO DOS TESTES")
    print("="*60)
    
    for nome, sucesso in resultados:
        status = "✅ PASSOU" if sucesso else "❌ FALHOU"
        print(f"{nome}: {status}")
    
    total = len(resultados)
    passou = sum(1 for _, s in resultados if s)
    print(f"\nTotal: {passou}/{total} testes passaram")

if __name__ == '__main__':
    print("⚠️  Certifique-se de que a API está rodando em http://localhost:8000")
    print("Execute: python src/api.py")
    input("\nPressione Enter para começar os testes...")
    
    executar_todos_testes()
