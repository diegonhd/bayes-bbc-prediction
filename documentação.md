# **DOCUMENTAÇÃO TÉCNICA E FUNDAMENTAÇÃO TEÓRICA**

**Projeto:** Classificador Multinomial Naive Bayes de Notícias da BBC  
**Disciplina:** Probabilidade e Estatística  
**Instituição:** Instituto Federal de Educação, Ciência e Tecnologia do Ceará (IFCE)  
**Integrantes:** André Queiroz Medeiros, Caio Veras Mota Barreto Alencar, Diego Amorim Vidal **Repositório:** [bayes-bbc-prediction](https://github.com/diegonhd/bayes-bbc-prediction)

## **1 Escolha e Análise da Base de Dados**

### **1.1 Identificação da Origem da Base de Dados**

A base de dados adotada neste trabalho é o conceituado corpus BBC News Dataset, disponibilizado originalmente para pesquisas acadêmicas na área de Recuperação de Informação e Aprendizado de Máquina pela University College Dublin (UCD) e consolidado na plataforma Kaggle.

O corpus reúne artigos jornalísticos em língua inglesa publicados pelo portal BBC News entre 2004 e 2005\. Trata-se de um conjunto de dados canônico na literatura de Processamento de Linguagem Natural (NLP) voltado à tarefa de classificação de texto supervisionada multiclasse.

### **1.2 Principais Características da Base de Dados**

| Característica | Especificação / Valor |
| :---: | :---: |
| Quantidade de Observações Brutas | 2.225 artigos jornalísticos |
| Registros Duplicados Removidos | 101 registros duplicados (99 cópias literais e 2 por espaçamento; 0 conflitos de classe) |
| Base Consolidada (Amostras Únicas) | 2.124 artigos jornalísticos |
| Quantidade de Variáveis Preditoras | 1 variável textual (text), que é vetorizada em um espaço de termos |
| Variável-Alvo (Target) | category (categórica nominal com 5 classes mutuamente exclusivas) |
| Classes Existentes | business, entertainment, politics, sport, tech |
| Presença de Valores Nulos/Ausentes | 0 valores nulos (dados 100% íntegros) |

### **2 Análise Exploratória dos Dados (EDA)**

A análise exploratória completa, precedida pela auditoria e remoção uniforme de duplicatas, foi desenvolvida no caderno interativo `src/eda.ipynb`.

#### **2.1 Investigação da Distribuição das Classes**

Após a eliminação das 101 duplicatas identificadas na base bruta (concentradas sobretudo na classe *Tech*, que possuía 54 ocorrências repetidas), a análise de frequência sobre os 2.124 artigos únicos demonstra que a base permanece bem balanceada entre as 5 classes (razão máxima de 1,45 : 1), impedindo que o estimador bayesiano desenvolva viés induzido por desproporção a priori:

| Categoria | Frequência Bruta | Duplicatas Removidas | Frequência Única | Proporção Relativa (%) |
| :---: | :---: | :---: | :---: | :---: |
| Business | 510 | 7 | 503 | 23,68% |
| Sport | 511 | 9 | 502 | 23,63% |
| Politics | 417 | 14 | 403 | 18,97% |
| Entertainment | 386 | 17 | 369 | 17,37% |
| Tech | 401 | 54 | 347 | 16,34% |
| **Total** | **2.225** | **101** | **2.124** | **100,00%** |

#### **2.2 Estatísticas Descritivas do Comprimento dos Artigos**

A análise do número de palavras por documento único revelou padrões textuais importantes:

| Métrica | Contagem de Palavras por Artigo |
| :---: | :---: |
| Média ($\mu$) | 390,5 palavras |
| Desvio Padrão ($\sigma$) | 245,2 palavras |
| Mínimo | 90 palavras |
| Mediana (Q2) | 336,5 palavras |
| Máximo | 4.492 palavras |

**2.2.1 Comportamento por Categoria:** As categorias *Tech* e *Politics* apresentam a maior média de extensão (aproximadamente 518 e 463 palavras por artigo, respectivamente), enquanto *Business*, *Sport* e *Entertainment* concentram textos mais curtos e dinâmicos (média entre 334 e 340 palavras), refletindo a natureza editorial dos relatos objetivos e de partidas.

**2.2.2 Boxplot:** Disponível em reports/figures/tamanho\_artigos\_por\_classe.png.

#### **2.3 Análise de Vocabulário e Nuvens de Palavras (WordClouds)**

Foram computadas as distribuições léxicas por categoria após a filtragem de ruídos:

**2.3.1 Business:** Predomínio de termos como *growth*, *economy*, *shares*, *market*, *bank*, *firm*, *sales*;

**2.3.2 Sport:** Termos como *game*, *win*, *match*, *player*, *cup*, *team*, *coach*, *season*;

**2.3.3 Politics:** Frequência dominante de *minister*, *government*, *labour*, *party*, *blair*, *election*, *tory*;

**2.3.4 Tech:** Destaque para *technology*, *mobile*, *software*, *users*, *digital*, *broadband*, *computer*;

**2.3.5 Entertainment:** Foco em *film*, *music*, *star*, *band*, *awards*, *actor*, *singer*, *festival*;

Gráficos: Exportados em reports/figures/wordclouds\_por\_categoria.png e reports/figures/top\_palavras\_por\_categoria.png

#### **2.4 Projeção Não-Linear com t-SNE (Scatterplot do Conjunto de Teste)**

Para verificar visualmente a separabilidade das 5 classes no espaço vetorial de 5.000 termos, aplicou-se o algoritmo t-SNE (t-Distributed Stochastic Neighbor Embedding) com redução para duas dimensões R²:

- Hiperparâmetros: n\_components=2, perplexity=30, max\_iter=1000 e random\_state=42.  
- Amostras Projetadas: Os 425 artigos únicos do conjunto de teste estratificado (80/20).

**2.4.1 Resultados Visuais:**

- A categoria Sport forma um cluster perfeitamente isolado e denso;  
  - As categorias Tech e Entertainment ocupam quadrantes bem definidos com agrupamentos coesos;  
  - As categorias Business e Politics encontram-se próximas na fronteira central, espelhando a sobreposição conceitual de termos jornalísticos e justificando as raras ambiguidades observadas na matriz de confusão.  
- Gráfico Gerado: Exportado em reports/figures/tsne\_dataset\_teste.png

### **3 Etapas de Pré-Processamento Adotadas**

O pipeline de pré-processamento, documentado em src/preprocessor.ipynb, aplica transformações padronizadas para reduzir a dimensionalidade e eliminar variabilidades ortográficas que não agregam valor discriminatório:

**3.1 Conversão para Minúsculas (Lowercasing):** Normaliza termos com diferentes capitalizações (ex.: *"Economy"* e *"economy"* tornam-se o mesmo token).

**3.2 Remoção de Pontuações e Símbolos Especiais:** Elimina caracteres de formatação, aspas e sinais gráficos através de expressões regulares.

**3.3 Remoção de Stopwords Customizadas:** Elimina termos de alta frequência e baixo conteúdo semântico, combinando:

- A lista clássica da biblioteca NLTK em inglês (179 palavras como *the*, *is*, *at*, *which*);  
- A lista `ENGLISH_STOP_WORDS` do Scikit-Learn (318 palavras);  
- Termos jornalísticos repetitivos e numerais por extenso da BBC (*said*, *would*, *mr*, *also*, *year*, *one*, *two*), totalizando 422 *stopwords* consolidadas.  

**3.4 Vetorização por Contagem Multinomial (CountVectorizer):**  
- Transforma cada documento $D$ em um vetor esparso de contagem de frequência de termos $x = (x_1, x_2, \dots, x_{|V|})$, onde $x_i$ é o número de vezes que a palavra $w_i$ ocorreu no texto.  
- Aplica-se tokenização restrita a palavras alfabéticas com 3 ou mais letras (`r"(?u)\b[a-zA-Z]{3,}\b"`), frequência mínima documental (`min_df=2`) para suprimir *hapax legomena*, corte superior (`max_df=0.95`) e limite nas `max_features=5000` palavras mais frequentes do treino.

**3.5 Dispensa de Reamostragem e Data Augmentation:** Optou-se deliberadamente por não aplicar técnicas sintéticas de *data augmentation* (como substituição por sinônimos ou paráfrase), pois o conjunto de treino já reúne mais de 660 mil ocorrências de palavras distribuídas de forma balanceada entre as 5 classes (razão máxima de 1,45 : 1), e variações sintéticas dos mesmos artigos reintroduziriam quase-duplicatas, inflando artificialmente as contagens $N_{k,i}$ e distorcendo as estimativas naturais de verossimilhança do modelo Multinomial.

---

## **4 Treinamento do Modelo com Naive Bayes**

O treinamento, validação e cálculo das métricas de desempenho foram desenvolvidos nos cadernos `src/train.ipynb` e `src/evaluate.ipynb`.

### **4.1 Carregamento, Deduplicação e Seleção de Variáveis:** A base `data/raw/bbc-text.csv` é carregada e higienizada antes da partição para eliminar vazamento entre treino e teste:

```py
df_raw = pd.read_csv("data/raw/bbc-text.csv")
df = (
    df_raw.assign(_text_norm=df_raw["text"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True).str.lower())
    .drop_duplicates(subset=["_text_norm"], keep="first")
    .drop(columns=["_text_norm"])
    .reset_index(drop=True)
)
X = df["text"]
y = df["category"]
```

### **4.2 Divisão em Treinamento e Teste com Estratificação:** Os 2.124 artigos únicos foram divididos em proporção 80% para treino e 20% para teste:

- Conjunto de Treinamento: 1.699 artigos únicos (utilizados exclusivamente para aprender os priors e as verossimilhanças léxicas).  
- Conjunto de Teste: 425 artigos únicos (reservados intocados para mensuração cega de generalização).  
- Estratificação (stratify=y): Garante rigorosamente a mesma distribuição proporcional das 5 classes em ambos os conjuntos, evitando distorções amostrais.  
- Semente Aleatória: random\_state=42 para permitir replicação determinística dos resultados.

### **5 O Algoritmo Multinomial Naive Bayes e a Suavização de Laplace**

#### **5.1 Formulação Matemática:** O classificador Naive Bayes baseia-se na aplicação da regra de Bayes sob a hipótese ingênua de independência condicional: assume-se que, dada a categoria ${C}_{k}$, a ocorrência de qualquer palavra ${w}_{i}$ é estatisticamente independente da ocorrência de qualquer outra palavra ${w}_{j}$:

[![P(C\_k \\mid D) = \\frac{P(C\_k) \\cdot P(D \\mid C\_k)}{P(D)}][image1]](https://saxarona.github.io/mathjax-viewer/?input=P\(C_k%20%5Cmid%20D\)%20%3D%20%5Cfrac%7BP\(C_k\)%20%5Ccdot%20P\(D%20%5Cmid%20C_k\)%7D%7BP\(D\)%7D#0)

Como o denominador $P(D) = \sum_j P(C_j) P(D \mid C_j)$ é constante para todas as classes candidatas em um dado documento, a classe predita $\hat{C}$ é obtida maximizando a probabilidade a posteriori conjunta:

 [![\\hat{C} = \\arg\\max\_{C\_k} \\left\[ P(C\_k) \\prod\_{i=1}^{\|V\|} P(w\_i \\mid C\_k)^{x\_i} \\right\]][image2]](https://saxarona.github.io/mathjax-viewer/?input=%5Chat%7BC%7D%20%3D%20%5Carg%5Cmax_%7BC_k%7D%20%5Cleft%5B%20P\(C_k\)%20%5Cprod_%7Bi%3D1%7D%5E%7B%7CV%7C%7D%20P\(w_i%20%5Cmid%20C_k\)%5E%7Bx_i%7D%20%5Cright%5D#0)

Para evitar o problema de subfluxo numérico (*arithmetic underflow*) decorrente do produto contínuo de milhares de probabilidades decimais próximas de zero, opera-se matematicamente no domínio dos logaritmos:

[![\\hat{C} = \\arg\\max\_{C\_k} \\left\[ \\ln P(C\_k) + \\sum\_{i=1}^{\|V\|} x\_i \\cdot \\ln P(w\_i \\mid C\_k) \\right\]][image3]](https://saxarona.github.io/mathjax-viewer/?input=%5Chat%7BC%7D%20%3D%20%5Carg%5Cmax_%7BC_k%7D%20%5Cleft%5B%20%5Cln%20P\(C_k\)%20%2B%20%5Csum_%7Bi%3D1%7D%5E%7B%7CV%7C%7D%20x_i%20%5Ccdot%20%5Cln%20P\(w_i%20%5Cmid%20C_k\)%20%5Cright%5D#0)

#### **5.2 Suavização de Laplace (Laplace Smoothing):** Se uma palavra do documento de teste não ocorreu na classe ${C}_{k}$ durante o treino, a contagem ${N}_{k,i}=0$ resultaria em $P(w_i \mid C_k) = 0$, zerando por consequência todo o produto de probabilidade daquela classe.

Para solucionar essa fragilidade, utiliza-se a Suavização aditiva de Laplace com hiperparâmetro $\alpha =1.0$:

[![P(w\_i \\mid C\_k) = \\frac{N\_{k,i} + \\alpha}{N\_k + \\alpha \\cdot \|V\|}][image4]](https://saxarona.github.io/mathjax-viewer/?input=P\(w_i%20%5Cmid%20C_k\)%20%3D%20%5Cfrac%7BN_%7Bk%2Ci%7D%20%2B%20%5Calpha%7D%7BN_k%20%2B%20%5Calpha%20%5Ccdot%20%7CV%7C%7D#0)

Onde:

- ${N}_{k,i}$ é o número de vezes que a palavra ${w}_{i}$ ocorreu nos artigos da classe ${C}_{k}$ no treino;  
- ${N}_{k}=\sum\limits_{i}^{}{N}_{k,i}$ é o total de palavras de todos os artigos da classe ${C}_{k}$;  
- $|V|$ é a cardinalidade do vocabulário total observado no treino.

### **6 Avaliação de Desempenho do Modelo**

A avaliação detalhada sobre os conjuntos de treino (1.699 artigos) e teste (425 artigos) foi salva em `reports/metricas_avaliacao.txt`:

#### **6.1 Tabela Consolidada de Métricas e Comparativo Treino vs. Teste**

| Categoria | Suporte (Teste) | Precisão | Revocação | F1-Score |
| :---: | :---: | :---: | :---: | :---: |
| Business | 101 | 0,9515 | 0,9703 | 0,9608 |
| Entertainment | 74 | 0,9726 | 0,9595 | 0,9660 |
| Politics | 81 | 0,9630 | 0,9630 | 0,9630 |
| Sport | 100 | 1,0000 | 0,9900 | 0,9950 |
| Tech | 69 | 0,9710 | 0,9710 | 0,9710 |
| **Média Ponderada / Total** | **425** | **0,9719** | **0,9718** | **0,9718** |

Comparação direta da taxa de acerto por categoria ($P(\hat{y} = C_k \mid y = C_k)$) entre treinamento e teste para verificação de generalização:

| Categoria | Acertos no Treino | Taxa no Treino (%) | Acertos no Teste | Taxa no Teste (%) | Gap (Treino - Teste) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Business | 394 / 402 | 98,01% | 98 / 101 | 97,03% | +0,98 p.p. |
| Entertainment | 294 / 295 | 99,66% | 71 / 74 | 95,95% | +3,72 p.p. |
| Politics | 319 / 322 | 99,07% | 78 / 81 | 96,30% | +2,77 p.p. |
| Sport | 401 / 402 | 99,75% | 99 / 100 | 99,00% | +0,75 p.p. |
| Tech | 276 / 278 | 99,28% | 67 / 69 | 97,10% | +2,18 p.p. |
| **Global** | **1.684 / 1.699** | **99,12%** | **413 / 425** | **97,18%** | **+1,94 p.p.** |

**6.2 Definição das Métricas:**

$$\mathrm{Acur\acute{a}cia} = \frac{\sum_{k=1}^{5} VP_k}{N_{\mathrm{teste}}} = \frac{413}{425} = 97,18\%$$

[![\\mathrm{Precis\\tilde{a}o} = \\frac{VP}{VP + FP}][image6]](https://saxarona.github.io/mathjax-viewer/?input=%5Cmathrm%7BPrecis%5Ctilde%7Ba%7Do%7D%20%3D%20%5Cfrac%7BVP%7D%7BVP%20%2B%20FP%7D#0)

[![\\mathrm{Revocaç\\tilde{a}o} = \\frac{VP}{VP + FN}][image7]](https://saxarona.github.io/mathjax-viewer/?input=%5Cmathrm%7BRevocac%CC%A7%5Ctilde%7Ba%7Do%7D%20%3D%20%5Cfrac%7BVP%7D%7BVP%20%2B%20FN%7D#0)

$$\mathrm{F1\text{-}Score} = 2 \cdot \frac{\mathrm{Precis\tilde{a}o} \cdot \mathrm{Revoca\c{c}\tilde{a}o}}{\mathrm{Precis\tilde{a}o} + \mathrm{Revoca\c{c}\tilde{a}o}}$$

#### **6.3 Matriz de Confusão**

A matriz de confusão quantifica acertos e dispersões entre os rótulos reais e os preditos no conjunto de teste deduplicado:

| Classe Real (H) \ Predito (V) | Business | Entertainment | Politics | Sport | Tech | Total |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Business | 98 | 1 | 1 | 0 | 1 | 101 |
| Entertainment | 1 | 71 | 1 | 0 | 1 | 74 |
| Politics | 2 | 1 | 78 | 0 | 0 | 81 |
| Sport | 0 | 0 | 1 | 99 | 0 | 100 |
| Tech | 2 | 0 | 0 | 0 | 67 | 69 |

Esportes: Precisão de 100% e Revocação de 99,00% (F1-Score de 0,9950), pois o léxico desportivo (*goal*, *cup*, *coach*, *striker*) é fortemente dissociado das demais editorias.

Erros Observados: Apenas 12 erros em 425 predições (2,82%). Os desvios concentram-se na fronteira conceitual entre artigos corporativos que tratam de regulações governamentais (confundindo *Business* com *Politics*) ou pautas corporativas de mídia e tecnologia.

Gráfico Térmico: Exportado em `reports/figures/matriz_confusao.png`.

#### **6.4 Justificativa Metodológica da Alta Performance (97,18% de Acurácia)**

Mesmo após a remoção rigorosa de todas as duplicatas da base bruta, o classificador atinge **97,18% de acurácia global** no teste (e **97,08% $\pm$ 0,53%** sob validação cruzada estratificada de 5 *folds*). No contexto formal do corpus BBC News, essa taxa de acerto é fundamentada por fatores teóricos, metodológicos e empíricos:

**6.4.1 Extensão dos Documentos e Acúmulo de Evidências Bayesianas:** Em tarefas de classificação sobre textos curtos (como tweets de 10 a 20 palavras), a acurácia média da literatura oscila entre 75% e 85% devido à escassez de contexto e alta ambiguidade.

No corpus higienizado da BBC, os artigos possuem extensão média de 390,5 palavras. Na formulação bayesiana:

[![\\ln P(C\_k \\mid D) \\propto \\ln P(C\_k) + \\sum\_{i=1}^{\|V\|} x\_i \\cdot \\ln P(w\_i \\mid C\_k)][image9]](https://saxarona.github.io/mathjax-viewer/?input=%5Cln%20P\(C_k%20%5Cmid%20D\)%20%5Cpropto%20%5Cln%20P\(C_k\)%20%2B%20%5Csum_%7Bi%3D1%7D%5E%7B%7CV%7C%7D%20x_i%20%5Ccdot%20%5Cln%20P\(w_i%20%5Cmid%20C_k\)#0)

O classificador acumula centenas de termos com carga discriminatória por documento. Esse acúmulo contínuo de verossimilhanças faz com que a probabilidade a posteriori da classe correta convirja assintoticamente para valores muito próximos de 100%.

**6.4.1.1 Consonância com o Estado da Arte na Literatura Científica:** O corpus BBC News (Greene & Cunningham, 2006, University College Dublin) é um dos *benchmarks* mais consolidados da área de NLP.

Artigos científicos canônicos que utilizam essa base registram historicamente acurácias entre 96,5% e 98,5% empregando Multinomial Naive Bayes, Support Vector Machines (SVM linear) ou Regressão Logística. A marca de 97,18% obtida sobre as observações estritamente únicas situa-se com exatidão nessa faixa da literatura acadêmica.

**6.4.1.2 Garantia Metodológica Contra Vazamento de Dados e Overfitting:** Todas as 101 duplicatas do CSV bruto foram eliminadas antes da partição amostral, e o vocabulário e as verossimilhanças foram estimados dentro de um `Pipeline` exclusivamente sobre os 1.699 artigos de treinamento.

A comparação entre a acurácia de treino (99,12%, com 15 erros residuais decorrentes da regularização por $\alpha = 1,0$ e `max_features=5000`) e a de teste (97,18%) resulta em um *gap* de apenas 1,94 p.p., comprovando que o modelo generaliza por regras estatísticas sem memorizar amostras.

**6.4.1.3 Ortogonalidade Semântica da Categoria Esportes:** O resultado de 100% de precisão e 99,00% de revocação em *Sport* decorre do fato de que o jargão esportivo em língua inglesa (*striker*, *midfielder*, *cup*, *coach*, *match*, *referee*, *championship*, *olympic*, *chelsea*, *arsenal*, *half-time*) é quase ortogonal aos tópicos econômicos, tecnológicos e governamentais, conforme ilustrado na projeção t-SNE em `reports/figures/tsne_dataset_teste.png`.

**6.4.1.4 Ressalva de Produção, Matérias Híbridas e Deriva Temporal:** Cabe registrar que o índice de 97,18% reflete a performance sobre artigos jornalísticos publicados pela BBC entre 2004 e 2005. Em operação aberta com notícias atuais raspadas via API, dois fatores reduzem naturalmente essa marca: (i) a **deriva temporal de vocabulário (*concept drift*)**, dado que o modelo atribui alta verossimilhança a entidades históricas da época (como *blair* e *tory* em *Politics*) e desconhece termos recentes (como *streaming*, *IA generativa* ou *criptoativos*); e (ii) matérias híbridas contemporâneas (ex.: compra multibilionária de clubes esportivos envolvendo regulação estatal), nas quais ocorrem disputas legítimas de fronteira entre *Sport*, *Business* e *Politics*.

[image1]: <data:image/png;base64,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>

[image2]: <data:image/png;base64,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>

[image3]: <data:image/png;base64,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>

[image4]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAMwAAAArCAYAAAA0Y2fIAAAEA0lEQVR4Xu2cAXLcIAxF92g5Wm6Wo7VDZtQq3/pCYHCA1ZvxbNAXAoPkeB23rz/JW/J6vX4cCOpfX1/o8pZcVyp5K1jBCJ72juRqJLRoPj8/0TQVaw6rsf4Mk2lIQbCCsWwzeXq8HtafYTINnaDl54+PD6U+n8BPj9fD+jNMpoEF89sJ2zs+zr03ToR5kZPtqCVauYWr+dyhJ3b5rYj99DxRu8vYaMk2WImkr9SWXmB2pOZXEh2P0gdteJuIsHHEPvrBhT1acjxWokWuzMw+gtbYusART7vD+IjJFrBkqiWa1tjV2+vv0drPmyuz32VO1GRbIkmInxpPq9HaJzLX0cyJmiyNl2gFptX6Cew3T41IbAT7YMGifpex0Q5n9OLvRjQJazqjt5/1pKxg2e5yiYhPKOQ45eU7uUri1TK6uFG/E8GCYWvB7DV6+z2JOUNMpoh9dby5My35j14fXCtcv3JxRZ9TMM8KF0CDdmyviHc+BU+zaPV/B95lTcyzZCdvXTmwvRq1YinUdOSU29OknUumeK8/WMmH7ZWw5msR8UF6+iT7c9l1L8nQjm2N9eQCY6M+GhxvJLPiJmtz2XVJMv1+D0s8y1YQO/aTuLrd+8w+ApvfCCKx9dpFjmR9LrvUsnE1X9SxbRHxiXAnCSP9Ij7JefzYdes2yqPmi3qtPZJowVg+lg2J+IxGzimP549/e6D24yLW8HwxFrbFNgvriZ6F5WPZkIhPud1sOZL1mVow+H2l5q8/R1CLxXSdvMyH2ZOzuRRMK+xvElggVhuxbHdhMVvtSNQvOYvvXZdk1kcUzxfjYRth9rvguXnjiF67RfJiJHvj7S1XgnjBWxkZqxdd3AxPe5rahaCmn4r8Ad47d6ZbvgJXGqj9u+sIcmvnTfYJZHz81Fi23wY3XTNif3bFW5eCpVk2gSsNeAO0wL4P/RbWfEad60h0cT8x59HxZlIrGOvW2/PnSiPeIKew6pVaF4y1D5btDqPjzYStSaHVXuBKsg16g73NHsXdMcqFx7qyz4AVjDe+5S9wJdkSTBAvMXrxEsoD59YbpwX58o9YNsHV0JDsBW4uvt6Eutgse5SevtaY+m0M1EaCsbGNeDpXki2wNlcnp6UXmB3B/9tBChJtte93bDxm11jF1kJrX8+fK8kWWIkaSTCrX5RabMSbj6cJ7LYqih4jEsfz4UqyNWXT2fcXnRA9heMllIVXFMw+Ehk/eq7enLiSLI+7sYEkLZ/Rt7o1Pf6sD7OPRMaPjuX5cSVZmkiiM70leSx6+mIfaePnDFrP1/PlSnIsd5O0tx/DejthJK3xvfPjSnIkOhm8xPDo7bcL3vlxJTkSLBj2YOCdyYJJkgayYJKkAa9g/gKvjh7MZcEL/AAAAABJRU5ErkJggg==>

[image5]: <data:image/png;base64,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>

[image6]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAKsAAAAlCAYAAAA9UhmxAAACr0lEQVR4Xu3aYY7cIAwFYI7G0bhZjtbK2vWWvtgGnGSSrN4noR1sQ5jizK+WQr/RH2OgKI85HO2nkugEteybEGXzVoMTHRI1VJQTUUNGOaIUr6EaBgxRQ0Y5ohRpqA2DZa7RpKZi8NvMeqIl1i8gzj1WnbUf0SmyzZVdR5SGTTfbgLiO6HJ90600H5uVPq6WXNNl1hAdtvoruVpPdJrZxtMm7cf2X8WDWG+UxhrEr9TK/hwjq/X0cvIWeZduNfJVss/SdRXi9As9pVmJhtis9BqzzVphbjUy5pGX1ziusWr6ee0+e3ANvdhW9peojVEhLvqmGTUC5qO5xqzPKsrjXMzGenqu2UEftJW1f3Sv1or3Mcw3I4b1mO9hTuYV5lgjJCbfmV7ojGbVPawhWvc5gjXWXj18bu1y3hovfhX8DhzzY2crTsJh1dZix1UtcV5FNfgFsFbmFeZYI7y4quXr5Zod9EFnNKvw4mqUF1EzCo1ZDbfSrPRS3qV6vNpW9rl+vsFcRHPMCY1ZZ5Z5K/uGRVaMXkAvvR+eWuZqM3lr3/4v1ntx+Vy7ucZ0bJAjogC+YEheqCgvrPxo3yu04j8zOo+Vs2J0s9GlRDkRrY9ylpVay+h5Xi6Kezm6SXQhDQMgutAoZ1mptYye1zBQ8r/GdBPvQrx4T2oaBr+tXvZKrSU6iyc6Y5Sjm8iFbEZshleXuejVeoTrG8wt1ncXrez3owewGqvB3KLr5LJ1WHvNyq4T+lwcI975Z9bSDfByZi8K1x11ZC/rLDhH1hp6uP7SWhcfOXLZunZmzJC6DYMDK/vTQ/SXtnJ5K7UzjuyXWctmfaHVXzGxWj8ju1/2LJk19ACrF5dtkEh2v8xZMmvoIWYvbiv//oOO/JVxltkzKOssEhtp5WuNDP1MtGS1WW/xF5BF9uj8hn5vAAAAAElFTkSuQmCC>

[image7]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAL0AAAAlCAYAAAAX4ugeAAAC+klEQVR4Xu2WDY7jMAiFfTQfjZvlaLtCGrbM68Ox0+40ybxPQjUP8E9MorYmBOcPMWQUxxia/csU4mRgMyNH4+xFEeIUjL7KM01b5ajpxWl5pTlHtaOYEB+lak6mIVWtU+lCfBzWuOhXsLzeuC7EaWBNb+BXeF1PJsQl6O170+MLUMFeFiEuQzSvZXEHNb24NPE3ZaWJV3KFOB2rX21ra/lCnI7ZBt7a4wXJdkp6e2zQx26WtLvT2/f/q7/hzKLVDW6N63chn616BuKmjC58FBPisowaexQT4rJUjV3pjus9jbOejelZ29KYrZV1jFd7QCJmaRyMYgHuwR4hcVXiUtF6ysmw5kANfYQ1T26uWT+DvoNaPhfOF9rId1zbUARi7hkTH4A9fCNawHTUVv0g65hjoGHc/Q4+ywk28J09P6h0cRFYczhMD41ZhmmZKhb6lsYjIi+sp9jeHoLqHAZ+ptL/B7g/2bo9UQWYvhGtIvJYPtOc0C2NKzDufgcfczIsnv0OfqbSA1sw8QHY5TsjfYaoZ/lMc7LOcuzrl83rfgcfc5zQZmIspzeuiwsxag7WhKiHxqj03p5jzGda/LLY1p4bvwJjec74tTQO0BcXIy46W6bSnVEsGMWc2TlYjhHdxz35oWFegDFL4wzmCXF67tSs1vjLnZmJG9F++jltja/ZG99jMNrrKPbruNODePUsVf1qw6zkMlbXy1R1lf4rudPD8LN0FL/YO+eo0UYxxkouY3U9J/KrWqaJG/DKhVe1zijGWMlleL2huMNe03cUxD2oLnyGqu7InKv5CNajz7A0xj1bGoubgZcd2gxRi3aEo3UOrj+zjw4+1uzViwtz9LKx7lVemYvtBX2ExV3b0ljclN6+X7Cl8QjWaLNE7YzNMJuXYTUra4qLExe9cuGeayi+wMramd6O1zLeOZc4MUca+N3NcXS+d3+d3z2fOCmrF72aP8PR+Y7sZZTf2zgubsLKJfdi/Core3CsPe8l+3t0FIT4aVab/qP8BSS8HJxIbaB7AAAAAElFTkSuQmCC>

[image8]: <data:image/png;base64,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>

[image9]: <data:image/png;base64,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>