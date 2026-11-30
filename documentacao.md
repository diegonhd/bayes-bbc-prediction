# Documentação Técnica e Fundamentação Teórica

**Projeto:** Classificador Multinomial Naive Bayes de Notícias da BBC  
**Disciplina:** Probabilidade e Estatística  
**Instituição:** Instituto Federal de Educação, Ciência e Tecnologia do Ceará (IFCE)  
**Integrantes:** André Queiroz Medeiros, Caio Veras Mota Barreto Alencar, Diego Amorim Vidal
**Repositório:** `bayes-bbc-prediction`

---

## 2.1 Escolha e Análise da Base de Dados

### 1. Identificação da Origem da Base de Dados
A base de dados adotada neste trabalho é o conceituado corpus **BBC News Dataset**, disponibilizado originalmente para pesquisas acadêmicas na área de Recuperação de Informação e Aprendizado de Máquina pela University College Dublin (UCD) e consolidado na plataforma Kaggle. 

O corpus reúne artigos jornalísticos em língua inglesa publicados pelo portal BBC News entre 2004 e 2005. Trata-se de um conjunto de dados canônico na literatura de Processamento de Linguagem Natural (NLP) voltado à tarefa de **classificação de texto supervisionada multiclase**.

---

### 2. Principais Características da Base de Dados

| Característica | Especificação / Valor |
|---|---|
| **Quantidade de Observações (Linhas)** | 2.225 artigos jornalísticos |
| **Quantidade de Variáveis Preditoras** | 1 variável textual (`text`), que é vetorizada em um espaço de termos |
| **Variável-Alvo (Target)** | `category` (categórica nominal com 5 classes mutuamente exclusivas) |
| **Classes Existentes** | `business`, `entertainment`, `politics`, `sport`, `tech` |
| **Presença de Valores Nulos/Ausentes** | 0 valores nulos (dados 100% íntegros) |
| **Registros Duplicados Removidos** | Nenhum registro corrompido ou sem conteúdo |

---

### 3. Análise Exploratória dos Dados (EDA)

A análise exploratória completa foi desenvolvida no caderno interativo [`src/eda.ipynb`]

#### 3.1 Investigação da Distribuição das Classes
A análise de frequência da variável-alvo demonstra que a base é balanceada entre as 5 classes, o que impede que o estimador bayesiano desenvolva viés induzido por desproporção a priori:

| Categoria | Frequência Absoluta | Proporção Relativa (%) |
|---|:---:|:---:|
| **Sport** | 511 | 22,97% |
| **Business** | 510 | 22,92% |
| **Politics** | 417 | 18,74% |
| **Tech** | 401 | 18,02% |
| **Entertainment** | 386 | 17,35% |
| **Total** | **2.225** | **100,00%** |


#### 3.2 Estatísticas Descritivas do Comprimento dos Artigos
A análise do número de palavras por documento revelou padrões textuais importantes:

| Métrica | Contagem de Palavras por Artigo |
|---|:---:|
| **Média ($\mu$)** | 383,9 palavras |
| **Desvio Padrão ($\sigma$)** | 215,8 palavras |
| **Mínimo** | 90 palavras |
| **Mediana (Q2)** | 337 palavras |
| **Máximo** | 4.492 palavras |

- **Comportamento por Categoria:** A categoria **Politics** e **Tech** apresentam a maior média de extensão (aproximadamente 450 a 500 palavras por artigo), enquanto **Sport** concentra textos mais curtos e dinâmicos (média de 330 palavras), refletindo a natureza editorial dos relatos de partidas.
- **Gráfico Boxplot/Histograma:** Disponível em `reports/figures/tamanho_artigos_por_classe.png`.

#### 3.3 Análise de Vocabulário e Nuvens de Palavras (WordClouds)
Foram computadas as distribuições léxicas por categoria após a filtragem de ruídos:
- **Business:** Predomínio de termos como *growth*, *economy*, *shares*, *market*, *bank*, *firm*, *sales*.
- **Sport:** Termos como *game*, *win*, *match*, *player*, *cup*, *team*, *coach*, *season*.
- **Politics:** Frequência dominante de *minister*, *government*, *labour*, *party*, *blair*, *election*, *tory*.
- **Tech:** Destaque para *technology*, *mobile*, *software*, *users*, *digital*, *broadband*, *computer*.
- **Entertainment:** Foco em *film*, *music*, *star*, *band*, *awards*, *actor*, *singer*, *festival*.
- **Gráficos:** Exportados em `reports/figures/wordclouds_por_categoria.png` e `reports/figures/top_palavras_por_categoria.png`

#### 3.4 Projeção Não-Linear com t-SNE (Scatterplot do Conjunto de Teste)
Para verificar visualmente a separabilidade das 5 classes no espaço vetorial de 5.000 termos, aplicou-se o algoritmo **t-SNE (t-Distributed Stochastic Neighbor Embedding)** com redução para duas dimensões ($\mathbb{R}^2$):
- **Hiperparâmetros:** `n_components=2`, `perplexity=30`, `max_iter=1000` e `random_state=42`.
- **Amostras Projetadas:** Os 445 artigos do conjunto de teste estratificado (80/20).
- **Resultados Visuais:** 
  - A categoria **Sport** forma um cluster perfeitamente isolado e denso;
  - As categorias **Tech** e **Entertainment** ocupam quadrantes bem definidos com agrupamentos coesos;
  - As categorias **Business** e **Politics** encontram-se próximas na fronteira central, espelhando a sobreposição conceitual de termos jornalísticos e justificando as raras ambiguidades observadas na matriz de confusão.
- **Gráfico Gerado:** Exportado em `reports/figures/tsne_dataset_teste.png`

---

### 4. Justificativa da Escolha das Variáveis no Modelo

No processamento de texto sob a ótica estatística, a variável bruta `text` não pode ser inserida diretamente em matrizes de cálculo numérico. É necessária a representação formal do documento no modelo vetorial **Bag-of-Words (BoW)**.

- **Variável Preditora Selecionada:** O texto integral do artigo (`text`). O conteúdo textual contém a riqueza léxica integral necessária para estimar a verossimilhança das palavras sob cada tópico.
- **Variável Excluída:** A base não continha metadados redundantes (como autor ou identificador numérico), garantindo que a predição derive puramente da semântica dos termos.

---

### 5. Etapas de Pré-Processamento Adotadas

O pipeline de pré-processamento, documentado em `src/preprocessor.ipynb`, aplica transformações padronizadas para reduzir a dimensionalidade e eliminar variabilidades ortográficas que não agregam valor discriminatório:

1. **Conversão para Minúsculas (Lowercasing):** Normaliza termos com diferentes capitalizações (ex.: *"Economy"* e *"economy"* tornam-se o mesmo token).
2. **Remoção de Pontuações e Símbolos Especiais:** Elimina caracteres de formatação, aspas e sinais gráficos através de expressões regulares (`r"[^a-zA-Z\s]"`).
3. **Remoção de Stopwords Customizadas:** Elimina termos de alta frequência e baixo conteúdo semântico, combinando:
   - A lista clássica da biblioteca NLTK em inglês (179 palavras como *the*, *is*, *at*, *which*);
   - A lista de stopwords do Scikit-Learn;
   - Termos jornalísticos repetitivos e genéricos da BBC (*said*, *would*, *mr*, *also*, *year*, *one*).
4. **Vetorização por Contagem Multinomial (`CountVectorizer`):** 
   - Transforma cada documento $D$ em um vetor esparso de contagem de frequência de termos $\mathbf{x} = (x_1, x_2, \dots, x_{|V|})$, onde $x_i$ é o número de vezes que a palavra $w_i$ ocorreu no texto.
   - Aplica-se restrição de frequência mínima documental (`min_df=2`) para suprimir erros tipográficos raros (hapax legomena) e `max_df=0.85` para ignorar termos quase universais.

---

## 2.2 Treinamento do Modelo com Naive Bayes

O treinamento, validação e cálculo das métricas de desempenho foram desenvolvidos nos cadernos `src/train.ipynb` e `src/evaluate.ipynb`

### 1. Carregamento e Seleção de Variáveis
A base `data/raw/bbc-text.csv` é carregada com a biblioteca Pandas:
```python
df = pd.read_csv("data/raw/bbc-text.csv")
X = df["text"]
y = df["category"]
```

---

### 2. Divisão em Treinamento e Teste com Estratificação
Os 2.225 artigos foram divididos em proporção **80% para treino** e **20% para teste**:

- **Conjunto de Treinamento:** 1.780 artigos (utilizados exclusivamente para aprender os priors e as verossimilhanças léxicas).
- **Conjunto de Teste:** 445 artigos (reservados intocados para mensuração cega de generalização).
- **Estratificação (`stratify=y`):** Garante rigorosamente a mesma distribuição proporcional das 5 classes em ambos os conjuntos, evitando distorções amostrais.
- **Semente Aleatória:** `random_state=42` para permitir replicação determinística dos resultados.

---

### 3. O Algoritmo Multinomial Naive Bayes e a Suavização de Laplace

#### 3.1 Formulação Matemática
O classificador Naive Bayes baseia-se na aplicação da regra de Bayes sob a **hipótese ingênua de independência condicional**: assume-se que, dada a categoria $C_k$, a ocorrência de qualquer palavra $w_i$ é estatisticamente independente da ocorrência de qualquer outra palavra $w_j$:

$$P(C_k \mid D) = \frac{P(C_k) \cdot P(D \mid C_k)}{P(D)}$$

Como o denominador $P(D) = \sum_j P(C_j) P(D \mid C_j)$ é constante para todas as classes candidatas em um dado documento, a classe predita $\hat{C}$ é obtida maximizando a probabilidade a posteriori conjunta:

$$\hat{C} = \arg\max_{C_k} \left[ P(C_k) \prod_{i=1}^{|V|} P(w_i \mid C_k)^{x_i} \right]$$

Para evitar o problema de subfluxo numérico (*arithmetic underflow*) decorrente do produto contínuo de milhares de probabilidades decimais próximas de zero, opera-se matematicamente no domínio dos logaritmos:

$$\hat{C} = \arg\max_{C_k} \left[ \ln P(C_k) + \sum_{i=1}^{|V|} x_i \cdot \ln P(w_i \mid C_k) \right]$$

#### 3.2 Suavização de Laplace (Laplace Smoothing)
Se uma palavra do documento de teste não ocorreu na classe $C_k$ durante o treino, a contagem $N_{k,i} = 0$ resultaria em $P(w_i \mid C_k) = 0$, zerando por consequência todo o produto de probabilidade daquela classe. 

Para solucionar essa fragilidade, utiliza-se a **Suavização aditiva de Laplace** com hiperparâmetro $\alpha = 1.0$:

$$P(w_i \mid C_k) = \frac{N_{k,i} + \alpha}{N_k + \alpha \cdot |V|}$$

Onde:
- $N_{k,i}$ é o número de vezes que a palavra $w_i$ ocorreu nos artigos da classe $C_k$ no treino;
- $N_k = \sum_{i} N_{k,i}$ é o total de palavras de todos os artigos da classe $C_k$;
- $|V|$ é a cardinalidade do vocabulário total observado no treino.

---

### 4. Avaliação de Desempenho do Modelo

A avaliação detalhada sobre os 445 artigos do conjunto de teste foi salva em `reports/metricas_avaliacao.txt`:

#### 4.1 Tabela Consolidada de Métricas

| Categoria | Suporte (Amostras) | Precisão (Precision) | Revocação (Recall) | F1-Score |
|---|:---:|:---:|:---:|:---:|
| **Business** | 102 | 0,9899 | 0,9608 | 0,9751 |
| **Entertainment** | 77 | 0,9744 | 0,9870 | 0,9806 |
| **Politics** | 84 | 0,9651 | 0,9881 | 0,9765 |
| **Sport** | 102 | 1,0000 | 1,0000 | 1,0000 |
| **Tech** | 80 | 0,9875 | 0,9875 | 0,9875 |
| **Média Ponderada (Weighted Avg)** | **445** | **0,9844** | **0,9843** | **0,9843** |
| **Acurácia Global** | \multicolumn{4}{c|}{**98,43% (438 acertos em 445 testes)**} |

- **Definição das Métricas:**
  - $\text{Acurácia} = \frac{VP + VN}{VP + VN + FP + FN} = 98,43\%$
  - $\text{Precisão} = \frac{VP}{VP + FP}$ (mede a confiabilidade dos alarmes positivos)
  - $\text{Revocação} = \frac{VP}{VP + FN}$ (mede a sensibilidade na identificação de artigos reais da categoria)
  - $\text{F1-Score} = 2 \cdot \frac{\text{Precisão} \cdot \text{Revocação}}{\text{Precisão} + \text{Revocação}}$ (média harmônica balanceada)

#### 4.2 Matriz de Confusão
A matriz de confusão quantifica acertos e dispersões entre os rótulos reais e os preditos:

| Classe Real \ Predito | Business | Entertainment | Politics | Sport | Tech | Total |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Business** | **98** | 1 | 2 | 0 | 1 | 102 |
| **Entertainment** | 0 | **76** | 1 | 0 | 0 | 77 |
| **Politics** | 0 | 1 | **83** | 0 | 0 | 84 |
| **Sport** | 0 | 0 | 0 | **102** | 0 | 102 |
| **Tech** | 1 | 0 | 0 | 0 | **79** | 80 |

- **Destaques Estatísticos:**
  - **Esportes:** Perfeição absoluta ($100\%$ de Precisão e Recall), pois o léxico desportivo (*goal*, *cup*, *coach*, *striker*) é fortemente dissociado das demais editorias.
  - **Erros Observados:** Apenas 7 erros em 445 predições. Os poucos desvios ocorrem na fronteira conceitual entre artigos corporativos que tratam de regulações governamentais (confundindo *Business* com *Politics*) ou notícias de regulação tecnológica.
  - **Gráfico Térmico:** Exportado em `reports/figures/matriz_confusao.png`.

#### 4.3 Justificativa Metodológica da Alta Performance (98,43% de Acurácia)
Em projetos de Aprendizado de Máquina, alcançar marcas como 98,43% de acurácia global e 100% de acerto em uma classe específica (*Sport*) desperta legitimamente a suspeita de *overfitting* ou vazamento de dados (*data leakage*). No entanto, no contexto formal do corpus BBC News, essa taxa de acerto é plenamente fundamentada por fatores teóricos, metodológicos e empíricos:

1. **Extensão dos Documentos e Acúmulo de Evidências Bayesianas:**
   - Em tarefas de classificação sobre textos curtos (como tweets de 10 a 20 palavras), a acurácia média da literatura oscila entre 75% e 85% devido à escassez de contexto e alta ambiguidade.
   - No corpus da BBC, os artigos possuem extensão média de **383,9 palavras**. Na formulação bayesiana:
     $$\ln P(C_k \mid D) \propto \ln P(C_k) + \sum_{i=1}^{|V|} x_i \cdot \ln P(w_i \mid C_k)$$
     O classificador acumula centenas de termos com carga discriminatória por documento. Esse acúmulo contínuo de verossimilhanças faz com que a probabilidade a posteriori da classe correta convirja assintoticamente para valores muito próximos de 100%.

2. **Consonância com o Estado da Arte na Literatura Científica:**
   - O corpus BBC News (Greene & Cunningham, 2006, University College Dublin) é um dos *benchmarks* mais consolidados da área de NLP.
   - Artigos científicos canônicos que utilizam essa base registram historicamente acurácias entre **97,0% e 98,5%** empregando Multinomial Naive Bayes, Support Vector Machines (SVM linear) ou Regressão Logística. A marca de 98,43% obtida neste projeto situa-se com exatidão na faixa de excelência já documentada pela literatura acadêmica.

3. **Garantia Metodológica Contra Vazamento de Dados (Data Leakage):**
   - O vocabulário e os parâmetros de verossimilhança foram aprendidos de forma estrita **apenas sobre os 1.780 artigos do conjunto de treinamento**.
   - Os 445 artigos de teste foram mantidos em isolamento absoluto até a predição final. A existência de 7 erros reais na matriz de confusão — concentrados nas zonas de sobreposição semântica entre *Business*, *Politics* e *Tech* — confirma que o modelo generaliza sobre regras estatísticas e não memorizou o conjunto de teste.

4. **Ortogonalidade Semântica da Categoria Esportes:**
   - O resultado de 100% em *Sport* decorre do fato de que o jargão esportivo em língua inglesa (*striker*, *midfielder*, *cup*, *coach*, *match*, *referee*, *championship*, *olympic*, *chelsea*, *arsenal*, *half-time*) é quase 100% ortogonal aos tópicos econômicos, tecnológicos e governamentais. A nuvem de pontos isolada no gráfico t-SNE `reports/figures/tsne_dataset_teste.png` comprova geometricamente essa descorrelação.

5. **Ressalva de Produção e Generalização no Mundo Real:**
   - Cabe registrar que o índice de 98,43% reflete a performance sobre artigos jornalísticos formais fechados da BBC News. Em um ambiente de produção aberto com matérias híbridas contemporâneas (ex.: a compra multibilionária de um clube de futebol por um fundo soberano envolvendo sanções geopolíticas), o modelo enfrentará disputas de fronteira legítimas entre *Sport*, *Business* e *Politics*.

---

### 5. Salvamento do Modelo Treinado

Para garantir portabilidade e desacoplamento entre o treinamento e o serviço web, o estimador `MultinomialNB` e o transformador `CountVectorizer` foram encapsulados em um `Pipeline` serializado via biblioteca `joblib`:

- **Artefato Gerado:** `models/bbc_multinomial_pipeline.joblib`

---

