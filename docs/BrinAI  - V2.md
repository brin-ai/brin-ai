# **1\. Visão Geral do Sistema**

BrinAI é um sistema multi-agente especialista na geração de **step definitions** BDD. A motivação de partida é o gargalo de frameworks como o Cucumber \[18\]: cada cenário Gherkin exige uma implementação manual precisa e minimamente correta antes que os testes possam executar, e esse mapeamento — embora aparentemente mecânico — é sensível a convenções de projeto, dependências proprietárias e padrões de assertion que variam entre equipes \[19, 20\]. A entrada do sistema é um **snapshot** de repositório contendo pelo menos: (a) a linguagem-alvo, (b) o conteúdo da **feature**, (c) o cenário-alvo e (d) o código-fonte do sistema. A saída é um arquivo de **step definitions** completo e executável ou, em caso de falha, um relatório estruturado do erro e da trajetória.

O loop do agente opera em quatro papéis distintos, inspirados no paradigma Plan-Execute-Evaluate-Correct, estratégia que sistemas agênticos recentes demonstraram ser superior ao prompting único em tarefas de engenharia de software \[16\] \[17\]. Cada agente é estruturado seguindo uma arquitetura ReAct \[24\] — um modelo de linguagem que raciocina e decide autonomamente quando interage com seu ambiente. Um grafo de estados orquestra os papéis de forma determinística, garantindo previsibilidade e auditabilidade no nível macro, enquanto delega a cada agente a autonomia de conduzir seu próprio raciocínio. O PlanningAgent lê o snapshot, monta o contexto determinístico e produz o plano de geração. O UnifiedStepsAgent escreve o arquivo completo de step definitions e o submete à avaliação. O CorrectionAgent repara o código que falhou, por meio de patches incrementais ou regeneração completa \[22\]. A camada avaliadora — composta pelo gate de pré-execução, pelo Docker, pela Error Analysis e pelo patch reranker — valida cada candidato e decide se o loop continua, escalona ou finaliza. Cada papel tem contratos de entrada e saída bem definidos; nenhum agente acessa diretamente o trabalho interno do outro, comunicando-se apenas pelo estado compartilhado.  **A Figura 1**, ilustra o pipeline completo descrito acima. Nas próximas seções é detalhado cada agente presente no pipeline.

*Figura 1\. Loop agêntico do BrinAI, inspirado no paradigma Plan-Execute-Evaluate-Correct \[15, 16\]. O PlanningAgent produz o ExecutionPlan consumido pelo UnifiedStepsAgent; a camada avaliadora — gate, Docker, Error Analysis e reranker — conduz o loop de correção até os testes passarem ou o orçamento se esgotar.*

# **2\. PlanningAgent**

## **2.1 Papel e princípio de design.** 

O PlanningAgent é o primeiro agente do loop e seu papel é transformar o snapshot bruto do repositório em um Plano de Execução (*ExecutionPlan*) rico e estruturado. Seu princípio de design central é a separação clara entre trabalho determinístico e trabalho de LLM — uma distinção que Wei et al. \[12\] e Liu et al. \[14\] apontam como fundamental para manter a confiabilidade de sistemas baseados em prompting. Tudo que pode ser extraído diretamente do repositório — detecção de linguagem e runtime, resolução de dependências, extração dos steps do cenário (inclusive os de Background, que possuem comportamento equivalente ao Setup em Testes de Unidade) e montagem do contexto de codebase — é computado por código determinístico e reunido em um dossiê estruturado. O LLM é então acionado para as decisões que genuinamente requerem compreensão de linguagem natural: escrever a estratégia de implementação e listar as armadilhas específicas do projeto.

## **2.2 Raciocínio agêntico e ferramentas.**

O modelo opera como um agente ReAct, dispondo de um conjunto de ferramentas de planejamento — extração de steps, resolução de dependências, exemplos de steps do projeto, contexto focal e plano de assertions. O contexto focal filtra o código do sistema para as linhas mais relevantes aos termos do cenário, identificadores e snippets de implementação, em técnica análoga à busca semântica de código \[9\]. Os exemplos de steps escaneiam step definitions existentes no projeto — excluindo o arquivo-alvo para evitar contaminação de dados — e resumem estilo local, assinaturas comuns e padrões de hooks. O agente decide autonomamente quais ferramentas acionar conforme o contexto disponível, e a telemetria de cada chamada é registrada para posterior análise.

## 

## **2.3 Formato de Saída**

O system prompt é intencionalmente mínimo, seguindo a premissa de que prompts focados e restritos produzem saídas mais consistentes do que instruções abertas \[13\], O modelo recebe o conjunto de artefatos necessários do projeto e deve devolver apenas um objeto JSON com dois campos — strategy (abordagem de implementação em 1–2 frases) e warnings (armadilhas do projeto). O prompt orienta que, havendo Background ou estado compartilhado entre cenários, a estratégia trate explicitamente o setup/teardown via hooks Before/After e steps idempotentes. Tais restrições permitem a criação de um plano auditável e o agente previsível, uma propriedade crítica para nosso contexto de aplicação \[11\]. Após a chamada, o Pipeline injeta no ExecutionPlan a memória do repositório. Essa memória também registra as abordagens que já falharam em snapshots anteriores do mesmo repositório durante a execução atual. Com isso, o gerador parte com uma vantagem inicial e evita becos sem saída já conhecidos.

# 

# **3\. UnifiedStepsAgent**

## **3.1 Geração unificada**

O UnifiedStepsAgent tem como responsabilidade produzir um arquivo completo e sintaticamente válido de step definitions. Atualmente, ele suporta TypeScript, JavaScript, Ruby e Java por meio de um pipeline de geração unificado com adaptações específicas por linguagem \[6\]\[8\]. O pipeline seleciona o conjunto de regras específico da linguagem e detecta as bibliotecas necessárias à execução dos testes (cliente HTTP, biblioteca de asserção, etc.) e, a partir disso, constrói o system prompt — que reúne a persona e o framework-alvo, o contrato de saída (produzir um arquivo executável, sem placeholders, com cada step resolvido por uma única definição e reutilizando os helpers/World do projeto), as regras do ecossistema da linguagem e as dependências permitidas, com preferência pelas bibliotecas HTTP e de asserção detectadas. Por sua vez, o user message organiza as seções de contexto das restrições mais fortes (os steps a implementar, as bibliotecas, a obrigação de usar as APIs reais do sistema em vez de mocks e o tratamento de DataTable/DocString e de Background) às de apoio — que, quando o RAG está ativo, incluem exemplos locais, código do sistema, o contexto recuperado e a feature completa —, respeitando a forma como os modelos de linguagem lidam com a informação em prompts longos \[14\]. Como agente ReAct, o gerador aciona suas ferramentas para confirmar dependências, exemplos e planos de assertions antes de escrever.

## **3.2 Validação local**

A resposta passa por validação em múltiplas dimensões. Basicamente, verifica se a saída não é conversacional, se não contém fences ou marcadores ou se o arquivo não está truncado. Também são verificados se todos os step patterns obrigatórios estão cobertos sem ambiguidade ou duplicação. Cada dimensão violada gera nova tentativa com uma mensagem de reforço que explicita a regra exata violada. Esgotadas as tentativas, uma camada de compatibilidade aplica reparos determinísticos por linguagem antes de encaminhar o resultado ao gate.

## **3.3 Gate, Docker e Error Analysis.**

O gate de pré-execução valida cada candidato localmente conforme sua validade sintática, cobertura de patterns, ausência de contaminação entre linguagens e restrições estruturais. Os candidatos reprovados retornam ao loop com motivo da falha estruturada. A motivação é direta: uma fração não trivial dos arquivos gerados por LLMs contém erros sintáticos detectáveis localmente em milissegundos \[8\], e submetê-los ao Docker desperdiçaria tempo e recursos. Os candidatos aprovados são encaminhados a um container Docker para serem executados. O Docker é o avaliador autoritativo, e irá compilar o projeto, executar o Cucumber com o arquivo de step definitions gerado e retornará o resultado do processamento. Em caso de erro, os logs são encaminhados ao Error Analysis, que os converte em sinais estruturados — como categoria principal, módulos faltantes, hints e fixes recomendados — e os encaminha para o loop de correção. Essa estratégia de tratamento foi adotada a partir de soluções similares na literatura. \[21\] \[20\].

# **4\. CorrectionAgent**

## **4.1 Papel e princípio de design.**

## O CorrectionAgent é invocado quando o Docker retorna uma falha de sua execução. Seu papel é realizar reparos cirúrgicos. O agente procura identificar o que quebrou, determinar o reparo com menor custo e entregar um candidato corrigido sem alterar o código que já funcionava. Essa abordagem se apoia na tradição de automated program repair \[22, 10\], adaptada ao domínio BDD: em vez de reparar código arbitrário, o agente opera sobre um arquivo de step definitions cujo contrato estrutural é verificável de forma determinística. O agente gera uma nova versão completa do arquivo de step definitions toda vez que ele detectar que o reparo incremental é inviável, e.g.,o erro é sistêmico, os patches já foram tentados sem sucesso ou a detecção de ciclos aciona escalação.

## **4.2 Fontes de memória da correção**

A correção é guiada por uma consolidação das falhas coletadas pelo Pipeline e injetado no prompt. Por exemplo, o código atual que falhou, o log do Docker, a localização da falha, o histórico deduplicado de todas as tentativas com suas lições aprendidas e um resumo da própria trajetória do gerador (a estratégia que ele seguiu e quantas vezes já falhou). A partir da terceira tentativa, quando há histórico suficiente, o agente sintetiza a causa-raiz recorrente das falhas e orienta a próxima tentativa \[15\].

## **4.3 Modalidades de correção.**

O agente de correção adapta a granularidade da edição à natureza do erro, equilibrando duas forças em tensão: preservar o que já funciona e ter alcance para consertar problemas estruturais. Isso o posiciona num espectro entre a edição cirúrgica e a reescrita total. Nas posições de menor impacto estão duas estratégias incrementais, que alteram apenas o trecho defeituoso e mantêm o restante do arquivo intacto, reduzindo o risco de introduzir novos erros no código que já passava. Elas não se distinguem pelo tamanho da edição, mas pelo formato em que a expressam — e, por consequência, pela robustez diante de modelos com saída menos confiável: a modalidade SEARCH/REPLACE representa a mudança como blocos delimitados por marcadores, tolerante a modelos que não garantem saída estruturada; a JSON Diff a representa como uma lista estruturada de correções, apropriada quando o modelo assegura saída bem-formada (JSON mode) e o erro está bem localizado. No extremo oposto, a regeneração completa reescreve o arquivo inteiro; de maior alcance e maior risco, é reservada aos casos em que as correções incrementais falham repetidamente, em que o erro é sistêmico — comprometendo a estrutura do arquivo como um todo — ou em que a detecção de ciclos indica que o agente está preso e precisa escalar a estratégia. A seleção cabe ao pipeline e é refeita a cada tentativa, combinando três sinais — quão localizado é o erro, quão confiável é a saída estruturada do modelo e o padrão de repetição entre tentativas —, podendo variar de uma tentativa para a seguinte.

A Error Analysis reconhece um conjunto de categorias de falha — módulo ausente, erro de sintaxe, steps indefinidos, referências a identificadores inexistentes, assertions incorretas, conexão recusada e variantes específicas de cada linguagem —, mapeando cada categoria a uma estratégia de correção típica que orienta o reparo da rodada seguinte.

## **4.4 Patch reranker e detecção de ciclos**

## 

## Em cada rodada de correção, o Pipeline decide, a partir da categoria do erro (classificada pelo módulo de análise de falhas) e de parâmetros de configuração — como o suporte do modelo a **JSON mode** e o modo de correção selecionado —, um subconjunto pré-definido de estratégias a acionar entre **search/replace**, **diff** estruturado em JSON e regeneração completa. Erros de **step** pendente/indefinido, por exemplo, acionam as três estratégias na mesma rodada; outras categorias usam apenas um subconjunto delas, e erros puramente de infraestrutura não acionam nenhuma mutação de código. Essa produção de múltiplos candidatos é, portanto, uma decisão explícita e determinística da orquestração — não uma amostragem estocástica de múltiplas saídas dentro de uma única chamada ao modelo: cada estratégia corresponde a uma chamada distinta ao CorrectionAgent. Quando mais de uma estratégia produz um patch válido, o patch reranker seleciona o melhor candidato antes da aplicação. O score combina cinco dimensões: similaridade com a última versão do arquivo gerado (estabilidade), superfície de edição relativa (impacto), fração de **patterns** cobertos sem ambiguidade (cobertura), resultado do **gate** (validação local) e alinhamento com a categoria de erro (relevância à causa-raiz). O Pipeline monitora a repetição da mesma categoria de erro em tentativas consecutivas e, ao detectar um ciclo, escalona para regeneração completa — salvaguarda contra o uso ineficiente das tentativas disponíveis.

# **5\. Subsistema RAG**

O RAG ancora a geração e a correção em exemplos reais de projetos existentes antes de o modelo produzir código, reduzindo alucinação e aumentando a precisão factual — benefício especialmente relevante em BDD, onde convenções de projeto variam mais que a sintaxe da linguagem \[1\]. O princípio de design central é fazer a unidade de recuperação coincidir com a unidade estrutural sendo gerada: cada chunk corresponde a exatamente uma definição de step (Given/When/Then), não a um documento ou janela de tamanho fixo, garantindo que todo exemplo recuperado seja diretamente comparável ao que está sendo escrito.

Definida essa granularidade, resta o problema de escolher, entre milhares de chunks, qual exemplo é de fato relevante — e aqui a similaridade semântica pura falha de duas formas: o vocabulário de steps Gherkin é frequentemente literal, e domínios funcionais distintos (UI, API, banco de dados, CLI) empregam idiomas de teste diferentes mesmo quando estruturalmente parecidos, de modo que um chunk semanticamente próximo porém de domínio errado pode induzir um padrão inadequado. O sistema corrige essas duas falhas com os mesmos dois mecanismos: classifica automaticamente o domínio da feature e o usa como filtro, e recupera em duas etapas hierárquicas — primeiro features inteiras estruturalmente semelhantes, depois os steps dentro desse conjunto —, preservando a coerência de um cenário completo em vez de fragmentos de features não relacionadas \[5\]. O score final combina similaridade semântica, correspondência de palavras-chave e metadados (60/30/10), ponderação que reflete a mesma hierarquia de evidências: o sinal semântico generaliza paráfrases, o lexical corrige o vocabulário exato que ele tende a diluir, e o de metadados apenas desempata \[4, 7\].

Esse mecanismo de recuperação, no entanto, não é aplicado com a mesma profundidade aos dois agentes que o consomem: o UnifiedStepsAgent escreve um arquivo do zero e se beneficia da reconstrução de um cenário completo e consistente com o domínio do projeto, usando a recuperação híbrida e hierárquica descrita acima; já o CorrectionAgent precisa apenas de um exemplo direto de como um padrão quebrado é normalmente corrigido, por isso usa recuperação semântica básica, sem filtro de domínio nem reordenação por feature.

# **6\. Arquitetura de Memória**

O BrinAI distingue três camadas de memória com escopos e tempos de vida distintos — conhecimento interno, memória de curto prazo e memória de longo prazo \[25\]. O conhecimento interno corresponde ao que já está codificado nos pesos do modelo pré-treinado — familiaridade geral com convenções de Cucumber/BDD, bibliotecas comuns e idiomas de teste —, disponível sem qualquer infraestrutura adicional, porém insuficiente para as convenções específicas de um projeto não observado durante o treinamento. Essa limitação motiva as duas camadas subsequentes, que injetam conhecimento externo ausente dos pesos: o ExecutionPlan produzido pelo PlanningAgent a partir do contexto determinístico do repositório (Seção 2\) e o subsistema RAG (Seção 5).

A memória de curto prazo abrange o que é produzido e consumido apenas durante o processamento do snapshot atual, sendo descartada ao final da execução. Em cada agente, um checkpointer próprio, indexado por thread, preserva a trajetória de raciocínio da invocação corrente — mensagens, ações de ferramenta, observações —, reiniciada a cada novo snapshot; na camada de orquestração, o PipelineState do grafo de estados, igualmente checkpointed por thread, acumula os registros de tentativa (código gerado, log de erro, estratégia de correção, bloqueador identificado) produzidos ao longo da execução em curso. Ambas as estruturas residem exclusivamente na memória do processo e são perdidas na transição entre snapshots.

A memória de longo prazo persiste além do escopo de um único snapshot. Um store namespaceado por repositório acumula os registros de falha de todos os snapshots já processados na sessão corrente, deduplicados por fingerprint e condensados em lições aprendidas que são reinjetadas no prompt de correção dos snapshots subsequentes do mesmo repositório — permitindo que um erro identificado em uma tentativa anterior informe tentativas futuras sem reprocessamento da base de código. Uma segunda forma de persistência, desacoplada do loop de execução, é fornecida pelo TrajectorySaver, que grava em disco uma trilha de auditoria — prompts enviados, ferramentas utilizadas, estratégia vencedora e a tentativa em que o sistema teve sucesso —, sobrevivendo a reinicializações do processo; diferente do store, porém, esses artefatos alimentam apenas a análise offline, não o loop de correção em si.

# 

# **Referências**

\[1\] Lewis, P. et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS, 2020\. arXiv:2005.11401.  
\[2\] Robertson, S. & Zaragoza, H. The Probabilistic Relevance Framework: BM25 and Beyond. FnTIR, 2009\. DOI:10.1561/1500000019.  
\[3\] Malkov, Y. A. & Yashunin, D. A. Efficient and Robust Approximate Nearest Neighbor Search using HNSW. IEEE TPAMI, 2018\. arXiv:1603.09320.  
\[4\] Reimers, N. & Gurevych, I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP, 2019\. arXiv:1908.10084.  
\[5\] Izacard, G. & Grave, E. Leveraging Passage Retrieval with Generative Models for Open Domain QA. EACL, 2021\. arXiv:2007.01282.  
\[6\] Feng, Z. et al. CodeBERT: A Pre-Trained Model for Programming and Natural Languages. EMNLP, 2020\. arXiv:2002.08155.  
\[7\] Husain, H. et al. CodeSearchNet Challenge: Evaluating the State of Semantic Code Search. arXiv:1909.09436, 2019\.  
\[8\] Chen, M. et al. Evaluating Large Language Models Trained on Code. arXiv:2107.03374, 2021\.  
\[9\] Cambronero, J. et al. When Deep Learning Met Code Search. FSE, 2019\. DOI:10.1145/3338906.3340458.  
\[10\] Drain, D. et al. Generating Bug-Fixes Using Pretrained Transformers. MAPS, 2021\. arXiv:2104.07896.  
\[11\] Brown, T. et al. Language Models are Few-Shot Learners. NeurIPS, 2020\. arXiv:2005.14165.  
\[12\] Wei, J. et al. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. NeurIPS, 2022\. arXiv:2201.11903.  
\[13\] Reynolds, L. & McDonell, K. Prompt Programming for Large Language Models. CHI Extended Abstracts, 2021\. arXiv:2102.07350.  
\[14\] Liu, P. et al. Pre-train, Prompt, and Predict: A Systematic Survey of Prompting Methods in NLP. ACM Computing Surveys, 2023\. arXiv:2107.13586.  
\[15\] Wang, L. et al. A Survey on Large Language Model based Autonomous Agents. arXiv:2308.11432, 2023\.  
\[16\] Yang, J. et al. SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering. arXiv:2405.15793, 2024\.  
\[17\] Hong, S. et al. MetaGPT: Meta Programming for Multi-Agent Collaborative Framework. arXiv:2308.00352, 2023\.  
\[18\] Soeken, M. et al. Assisted BDD for Embedded Systems. ICSE, 2012\. DOI:10.1109/ICSE.2012.6227109.  
\[19\] Kamalakar, S. et al. Test Case Generation from Requirements: A Survey. IJCA, 2013\. DOI:10.5120/10649-5603.  
\[20\] Ricca, F. & Tonella, P. Analysis and Testing of Web Applications. ICSE, 2001\. DOI:10.1109/ICSE.2001.919092.  
\[21\] Just, R. et al. Defects4J: A Database of Existing Faults to Enable Controlled Testing Studies. ISSTA, 2014\. DOI:10.1145/2610384.2628055.  
\[22\] Pan, R. et al. Towards Automatically Fixing Bugs in Programs with Large Language Models. arXiv:2205.10583, 2022\.  
\[23\] Luan, Y. et al. Sparse, Dense, and Attentional Representations for Text Retrieval. TACL, 2021\. arXiv:2005.00181.  
\[24\] Yao, S. et al. ReAct: Synergizing Reasoning and Acting in Language Models. arXiv:2210.03629, 2022\.  
\[25\] Huyen, C. AI Engineering: Building Applications with Foundation Models. O'Reilly, 2025\. 