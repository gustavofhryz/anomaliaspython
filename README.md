<img width="905" height="665" alt="output" src="https://github.com/user-attachments/assets/e7da569e-0e71-4945-a934-6ccd9b206711" />

# Detecção de Fraudes em Cartão de Crédito

Projeto de Machine Learning para detecção de transações fraudulentas em um dataset altamente desbalanceado, comparando Regressão Logística (baseline) e XGBoost, com ajuste de limiar de decisão e explicabilidade via SHAP.

## Sumário

- [1. O Problema e o Desafio do Desbalanceamento](#1-o-problema-e-o-desafio-do-desbalanceamento)
- [2. Preparação dos Dados](#2-preparação-dos-dados)
- [3. Comparação de Modelos e Métricas](#3-comparação-de-modelos-e-métricas)
- [4. Explicabilidade com SHAP](#4-explicabilidade-com-shap)
- [5. Resultados](#5-resultados)
- [6. Pré-requisitos](#6-pré-requisitos)
- [7. Instalação](#7-instalação)
- [8. Como Executar](#8-como-executar)
- [9. Estrutura do Projeto](#9-estrutura-do-projeto)
- [10. Licença](#10-licença)

## 1. O Problema e o Desafio do Desbalanceamento

O problema central deste projeto é a extrema raridade de transações fraudulentas em comparação com transações legítimas (geralmente entre 0,17% e 0,5% do dataset).

Por que o desbalanceamento muda a forma de avaliar? Um modelo "ingênuo" que preveja sempre "não fraude" teria acurácia acima de 99%, mas seria inútil na prática, pois deixaria passar 100% das fraudes. Por isso, a **acurácia não é uma métrica confiável** neste cenário. A avaliação foca na classe minoritária (fraude), usando **Recall (Revocação)**, **Precision (Precisão)** e **F1-Score**.

## 2. Preparação dos Dados

- Remoção de colunas temporais irrelevantes (`Time`).
- Transformação logarítmica (`np.log1p`) na coluna `Amount`, para lidar com a assimetria dos valores monetários.
- Divisão estratificada dos dados (`stratify=y`), garantindo que a proporção de fraudes seja mantida nos conjuntos de treino e de teste.
- Padronização das variáveis preditoras com `StandardScaler`.

## 3. Comparação de Modelos e Métricas

- **Regressão Logística (Baseline):** ponto de partida para estabelecer a linha de base de performance linear.
- **XGBoost:** apresentou capacidade superior de capturar padrões complexos e não lineares nas transações.
- **Ajuste de Limiar (Threshold Tuning):** em vez de usar o limiar padrão de 0,5, a curva Precision-Recall foi calculada para encontrar o limiar que maximiza o F1-Score, equilibrando falsos positivos e falsos negativos de acordo com a criticidade do negócio.

## 4. Explicabilidade com SHAP

O uso do **SHAP (SHapley Additive exPlanations)** permitiu abrir a "caixa-preta" do modelo XGBoost, mostrando visualmente quais variáveis (features anonimizadas por PCA e valor da transação) tiveram maior peso e influência na decisão de classificar uma transação como fraude ou legítima.

## 5. Resultados

Limiar ótimo encontrado por F1-Score: **0,1615**

Relatório de classificação (XGBoost com threshold ajustado):

```
              precision    recall  f1-score   support

           0       0.99      1.00      1.00       991
           1       0.67      0.22      0.33         9
```

Interpretação: a classe 0 (legítima) tem desempenho quase perfeito. A classe 1 (fraude) tem precisão de 0,67, mas recall de 0,22, ou seja, o modelo identifica apenas uma parte das fraudes. Com apenas 9 casos de fraude no conjunto de teste, essas métricas são instáveis e devem ser interpretadas com cautela.

## 6. Pré-requisitos

- Python 3.9 ou superior
- pip
- Dataset de transações de cartão de crédito (`[NOME_DO_ARQUIVO.csv]`, por exemplo `creditcard.csv`), colocado na pasta `[PASTA_DOS_DADOS]`

## 7. Instalação

1. Clone o repositório:

```bash
git clone https://github.com/gustavofhryz/anomaliaspython.git
cd anomaliaspython
```

2. (Recomendado) Crie e ative um ambiente virtual:

```bash
python -m venv venv
```

No Windows:

```bash
venv\Scripts\activate
```

No Linux ou macOS:

```bash
source venv/bin/activate
```

3. Instale as dependências:

```bash
pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn
```

> Se houver um arquivo `requirements.txt`, use: `pip install -r requirements.txt`

## 8. Como Executar

1. Confirme que o dataset está em `[PASTA_DOS_DADOS]/[NOME_DO_ARQUIVO.csv]`.
2. Execute o script principal:

```bash
python [NOME_DO_SCRIPT].py
```

3. O script irá:
   - carregar e exibir as dimensões do dataset e a distribuição de fraudes;
   - treinar a Regressão Logística (baseline) e o XGBoost;
   - calcular o limiar ótimo pela curva Precision-Recall;
   - exibir o relatório de classificação;
   - gerar a explicação SHAP do modelo.

Exemplo de saída esperada no terminal:

```
Dimensões do Dataset: (5000, 32)
Distribuição de Fraudes: 99,12% legítimas / 0,88% fraudes
Treinando Regressão Logística (Baseline)...
Treinando XGBoost...
Melhor Limiar (Threshold) encontrado por F1-Score: 0.1615
```

## 9. Estrutura do Projeto

```
anomaliaspython/
├── PythonProject1/      # Código-fonte do projeto
├── LICENSE              # Licença GPL-3.0
├── README.md            # Este arquivo
└── output.JPG           # Imagem com o resultado da execução
```

## 10. Licença 

Este projeto está licenciado sob a GPL-3.0. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.

# anomalias-python
