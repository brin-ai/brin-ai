# 📚 BrinAI - Documentação Completa

## Índice

1. [Visão Geral](#visão-geral)
2. [Arquitetura](#arquitetura)
3. [Sistema RAG](#sistema-rag)
4. [Agentes](#agentes)
5. [Releases e Implementações](#releases-e-implementações)
6. [Avaliação](#avaliação)
7. [Referências Científicas](#referências-científicas)

---

## Política de Releases

Toda release nova deve atualizar, no mínimo:
- **[CHANGES.md](./CHANGES.md)** com resumo das mudanças, data e impacto
- **este índice** quando houver novo documento de release, arquitetura, avaliação ou operação
- **[../README.md](../README.md)** quando a release alterar uso, CLI, capacidades, fluxo do pipeline ou métricas

Use `docs/CHANGES.md` como fonte canônica de histórico e os documentos `RELEASE_*.md` para aprofundamentos pontuais.

---

## Visão Geral

BrinAI é um sistema multi-agente para geração automática de **step definitions BDD** (Behavior-Driven Development) usando LLMs. O sistema suporta múltiplas linguagens (Ruby, TypeScript, JavaScript, Java) e utiliza técnicas avançadas de RAG (Retrieval-Augmented Generation) para melhorar a qualidade do código gerado.

**Características principais**:
- 🤖 Sistema multi-agente (Planning → Steps → Correction)
- 🔍 RAG híbrido com chunking semântico específico para BDD
- 🌍 Suporte a 4 linguagens de programação
- 🧬 Seleção por famílias coder válidas para benchmarks small/medium/large
- 📊 Tracking completo de trajetórias para análise
- 🐳 Validação em Docker containers isolados
- 📈 Comparação baseline vs RAG-enhanced

---

## Arquitetura

### Documentos:
- **[GUIA_AGENTES_TOOLS_RAG.md](./GUIA_AGENTES_TOOLS_RAG.md)** - Guia didatico completo de agentes, tools, memoria, evaluator e RAG
- **[ARCHITECTURE.md](./ARCHITECTURE.md)** - Arquitetura completa do sistema
- **[AI_ENGINEERING_AGENT_ARCHITECTURE.md](./AI_ENGINEERING_AGENT_ARCHITECTURE.md)** - Diagrama de agentes inspirado em *AI Engineering*
- **[IMPLEMENTATION_COMPLETE.md](./IMPLEMENTATION_COMPLETE.md)** - Detalhes de implementação

### Componentes Principais:

```
┌─────────────────────────────────────────────────────────────┐
│                      BrinAI Pipeline                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐  │
│  │   Planning   │───│    Steps     │───│  Correction  │  │
│  │    Agent     │   │    Agent     │   │    Agent     │  │
│  └──────────────┘   └──────────────┘   └──────────────┘  │
│         │                   │                   │          │
│         └───────────────────┴───────────────────┘          │
│                             │                              │
│                    ┌────────▼────────┐                     │
│                    │   RAG Manager   │                     │
│                    │  (Hybrid Search)│                     │
│                    └────────┬────────┘                     │
│                             │                              │
│            ┌────────────────┼────────────────┐            │
│            │                │                │            │
│     ┌──────▼──────┐  ┌─────▼─────┐  ┌───────▼──────┐    │
│     │  BDD Step   │  │  Hybrid   │  │    Redis     │    │
│     │   Chunker   │  │ Retriever │  │ Vector Store │    │
│     └─────────────┘  └───────────┘  └──────────────┘    │
│                                                           │
└───────────────────────────────────────────────────────────┘
```

### Fluxo de Execução:

1. **PlanningAgent**: Analisa feature file e gera ExecutionPlan
2. **UnifiedStepsAgent**: Gera step definitions (com RAG opcional)
3. **Validação sintática**: Pre-validação antes do Docker
4. **Docker execution**: Executa testes em container isolado
5. **CorrectionAgent**: Corrige erros usando diffs cirúrgicos (com RAG opcional)
6. **TrajectorySaver**: Salva toda a trajetória para análise

---

## Sistema RAG

### Documentos:
- **[GUIA_AGENTES_TOOLS_RAG.md](./GUIA_AGENTES_TOOLS_RAG.md)** - Explicacao integrada de como o RAG se conecta aos agentes e ao pipeline
- **[RAG.md](./RAG.md)** - Documentação completa do RAG
- **[IMPLEMENTATION_RAG_SUMMARY.md](./IMPLEMENTATION_RAG_SUMMARY.md)** - Resumo da implementação

### Componentes RAG:

#### 1. **BDD-Specific Chunking**
- **Arquivo**: `src/rag/bdd_chunker.py`
- **Estratégia**: 1 step = 1 chunk (unidade semântica atômica)
- **Metadados**: step_type, pattern, keywords, dependencies, assertion_lib, interaction_type

**Referências**:
- Feng et al. (2020) - CodeBERT: "Preserve syntactic units as atomic chunks"
- Husain et al. (2019) - CodeSearchNet: "Pair documentation with code as single unit"

#### 2. **Hybrid Retrieval**
- **Arquivo**: `src/rag/hybrid_retriever.py`
- **Estratégia**: Combina semantic search (60%) + keyword matching BM25 (30%) + metadata boosting (10%)

**Referências**:
- Robertson & Zaragoza (2009) - "The Probabilistic Relevance Framework: BM25 and Beyond"
- Chen et al. (2021) - "Evaluating Large Language Models Trained on Code"
- Husain et al. (2019) - CodeSearchNet: "Hybrid search outperforms pure neural by 15-25%"

#### 3. **Vector Store**
- **Arquivo**: `src/rag/vector_store.py`
- **Tecnologia**: Redis Stack com HNSW index
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2, 384 dims)

**Referências**:
- Malkov & Yashunin (2018) - "Efficient and robust approximate nearest neighbor search using HNSW"
- Reimers & Gurevych (2019) - "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks"

### Arquitetura RAG:

```
┌─────────────────────────────────────────────────────────┐
│                    RAG Pipeline                          │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  1. Dataset Loading (RAGDataset.jsonl)                  │
│     ↓                                                    │
│  2. BDD Step Parsing (regex por linguagem)              │
│     ↓                                                    │
│  3. Semantic Chunking (1 step = 1 chunk)                │
│     ↓                                                    │
│  4. Embedding Generation (SBERT)                        │
│     ↓                                                    │
│  5. Vector Storage (Redis HNSW)                         │
│     ↓                                                    │
│  6. Hybrid Retrieval:                                   │
│     • Semantic similarity (vector search)               │
│     • Keyword matching (BM25)                           │
│     • Metadata filtering (step_type, interaction)       │
│     ↓                                                    │
│  7. Context Building (formata para LLM)                 │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

---

## Agentes

### Documentos:
- **[GUIA_AGENTES_TOOLS_RAG.md](./GUIA_AGENTES_TOOLS_RAG.md)** - Passo a passo de cada agente, prompts, saidas, tools e memoria
- **[RELEASE_UNIFIED_AGENT.md](./RELEASE_UNIFIED_AGENT.md)** - Agente unificado
- **[PROMPT_REFACTORING.md](./PROMPT_REFACTORING.md)** - Refatoração de prompts

### 1. PlanningAgent
- **Arquivo**: `src/agents/planning_agent.py`
- **Responsabilidade**: Analisa feature file e gera ExecutionPlan
- **Saída**: ExecutionPlan com steps, linguagem, dependências, comandos Docker

**Referências**:
- Wei et al. (2022) - "Chain-of-Thought Prompting Elicits Reasoning in LLMs"

### 2. UnifiedStepsAgent
- **Arquivo**: `src/agents/unified_steps_agent.py`
- **Responsabilidade**: Gera step definitions para qualquer linguagem
- **Características**:
  - Templates adaptáveis por linguagem
  - Detecção automática de HTTP libs e assertion frameworks
  - Prefilling inteligente
  - Suporte RAG opcional

**Referências**:
- Brown et al. (2020) - "Language Models are Few-Shot Learners" (prefilling)
- Feng et al. (2020) - CodeBERT (code generation)

### 3. CorrectionAgent
- **Arquivo**: `src/agents/correction_agent.py`
- **Responsabilidade**: Corrige código com base em errors
- **Estratégias**:
  - Diffs cirúrgicos (modo otimizado)
  - Regeneração completa (fallback)
  - ErrorHistory para evitar loops
  - Suporte RAG opcional

**Referências**:
- Chen et al. (2021) - "Evaluating Large Language Models on Code"
- Drain et al. (2021) - "Generating Bug Fixes using Pre-trained Transformers"

### Prompts Robustos

**Abordagem**: Prompts positivos com exemplos concretos (não negativos/proibições)

**Referências**:
- Reynolds & McDonell (2021) - "Prompt Programming for Large Language Models"
- Liu et al. (2021) - "Pre-train, Prompt, and Predict: A Systematic Survey"

---

## Releases e Implementações

### Histórico de Releases:

1. **[RELEASE_UNIFIED_AGENT.md](./RELEASE_UNIFIED_AGENT.md)** - Agente unificado substituindo 3 agentes especializados
2. **[RELEASE_TRAJECTORY_SAVER.md](./RELEASE_TRAJECTORY_SAVER.md)** - Sistema de tracking de trajetórias
3. **[RELEASE_MODEL_LOGGING.md](./RELEASE_MODEL_LOGGING.md)** - Logging por modelo
4. **[RELEASE_NOTES_COMPLETE.md](./RELEASE_NOTES_COMPLETE.md)** - Release notes consolidadas
5. **[CHANGES.md](./CHANGES.md)** - Fonte canônica do changelog e referência obrigatória para novas releases

### Implementações Técnicas:

- **[IMPLEMENTATION_SUMMARY.md](./IMPLEMENTATION_SUMMARY.md)** - Resumo geral
- **[IMPLEMENTATION_TRAJECTORY.md](./IMPLEMENTATION_TRAJECTORY.md)** - Detalhes do trajectory tracking
- **[IMPLEMENTATION_RAG_SUMMARY.md](./IMPLEMENTATION_RAG_SUMMARY.md)** - Implementação do RAG
- **[CHANGES.md](./CHANGES.md)** - Changelog detalhado

---

## Avaliação

### Documentos:
- **[EVAL.md](./EVAL.md)** - Metodologia de avaliação
- **[EXEMPLO_OUTPUT_MODELOS.md](./EXEMPLO_OUTPUT_MODELOS.md)** - Exemplos de output

### Métricas:

1. **Taxa de Sucesso**: % de cenários que passam nos testes
2. **Tentativas Médias**: Número médio de tentativas até sucesso
3. **Qualidade do Código**: Análise de complexidade, cobertura
4. **RAG Impact**: Comparação baseline vs RAG-enhanced

### Modelos Avaliados:

- **Small**: qwen2.5-coder:1.5b, deepseek-coder-v2:16b
- **Medium**: qwen2.5-coder:7b, qwen2.5-coder:14b, deepseek-coder:6.7b
- **Large**: qwen2.5-coder:32b, deepseek-coder:33b
- **Gemini**: gemini-1.5-flash, gemini-1.5-pro

---

## Referências Científicas

**📖 [REFERENCES.md](./REFERENCES.md) - Lista completa com DOIs, arXiv links e citações BibTeX**

### RAG & Information Retrieval

1. **Lewis et al. (2020)** - "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"  
   *Proceedings of NeurIPS 2020*  
   https://arxiv.org/abs/2005.11401

2. **Robertson & Zaragoza (2009)** - "The Probabilistic Relevance Framework: BM25 and Beyond"  
   *Foundations and Trends in Information Retrieval, Vol. 3, No. 4*  
   DOI: 10.1561/1500000019

3. **Malkov & Yashunin (2018)** - "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs"  
   *IEEE Transactions on Pattern Analysis and Machine Intelligence*  
   https://arxiv.org/abs/1603.09320

4. **Reimers & Gurevych (2019)** - "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks"  
   *Proceedings of EMNLP 2019*  
   https://arxiv.org/abs/1908.10084

5. **Izacard & Grave (2021)** - "Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering"  
   *Proceedings of EACL 2021*  
   https://arxiv.org/abs/2007.01282

### Code Generation & Understanding

6. **Feng et al. (2020)** - "CodeBERT: A Pre-Trained Model for Programming and Natural Languages"  
   *Proceedings of EMNLP 2020*  
   https://arxiv.org/abs/2002.08155

7. **Husain et al. (2019)** - "CodeSearchNet Challenge: Evaluating the State of Semantic Code Search"  
   *arXiv preprint*  
   https://arxiv.org/abs/1909.09436

8. **Chen et al. (2021)** - "Evaluating Large Language Models Trained on Code"  
   *arXiv preprint*  
   https://arxiv.org/abs/2107.03374

9. **Cambronero et al. (2019)** - "When Deep Learning Met Code Search"  
   *Proceedings of FSE 2019*  
   https://dl.acm.org/doi/10.1145/3338906.3340458

10. **Drain et al. (2021)** - "Generating Bug-Fixes Using Pretrained Transformers"  
    *Proceedings of MAPS 2021*  
    https://arxiv.org/abs/2104.07896

### LLMs & Prompting

11. **Brown et al. (2020)** - "Language Models are Few-Shot Learners"  
    *Proceedings of NeurIPS 2020*  
    https://arxiv.org/abs/2005.14165

12. **Wei et al. (2022)** - "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"  
    *Proceedings of NeurIPS 2022*  
    https://arxiv.org/abs/2201.11903

13. **Reynolds & McDonell (2021)** - "Prompt Programming for Large Language Models: Beyond the Few-Shot Paradigm"  
    *Extended Abstracts of CHI 2021*  
    https://arxiv.org/abs/2102.07350

14. **Liu et al. (2021)** - "Pre-train, Prompt, and Predict: A Systematic Survey of Prompting Methods in NLP"  
    *arXiv preprint*  
    https://arxiv.org/abs/2107.13586

### Agentic Systems

15. **Wang et al. (2023)** - "A Survey on Large Language Model based Autonomous Agents"  
    *arXiv preprint*  
    https://arxiv.org/abs/2308.11432

16. **Yang et al. (2023)** - "SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering"  
    *arXiv preprint*  
    https://arxiv.org/abs/2405.15793

17. **Hong et al. (2023)** - "MetaGPT: Meta Programming for Multi-Agent Collaborative Framework"  
    *arXiv preprint*  
    https://arxiv.org/abs/2308.00352

### BDD & Software Testing

18. **Soeken et al. (2012)** - "Assisted BDD for Embedded Systems"  
    *Proceedings of ICSE 2012*  
    DOI: 10.1109/ICSE.2012.6227109

19. **Kamalakar et al. (2013)** - "Test Case Generation from Requirements: A Survey"  
    *International Journal of Computer Applications*  
    DOI: 10.5120/10649-5603

20. **Ricca & Tonella (2001)** - "Analysis and Testing of Web Applications"  
    *Proceedings of ICSE 2001*  
    DOI: 10.1109/ICSE.2001.919092

### Error Analysis & Debugging

21. **Just et al. (2014)** - "Defects4J: A Database of Existing Faults to Enable Controlled Testing Studies"  
    *Proceedings of ISSTA 2014*  
    https://dl.acm.org/doi/10.1145/2610384.2628055

22. **Pan et al. (2022)** - "Towards Automatically Fixing Bugs in Programs with Large Language Models"  
    *arXiv preprint*  
    https://arxiv.org/abs/2205.10583

---

## Como Usar Esta Documentação

### Para Desenvolvedores:
1. Comece com [ARCHITECTURE.md](./ARCHITECTURE.md) para entender o sistema
2. Leia [RAG.md](./RAG.md) para detalhes do sistema RAG
3. Consulte [IMPLEMENTATION_COMPLETE.md](./IMPLEMENTATION_COMPLETE.md) para implementação

### Para Pesquisadores:
1. Veja [EVAL.md](./EVAL.md) para metodologia de avaliação
2. Consulte a seção de Referências Científicas para papers relevantes
3. Use [EXEMPLO_OUTPUT_MODELOS.md](./EXEMPLO_OUTPUT_MODELOS.md) para exemplos

### Para Usuários:
1. Leia o README principal na raiz do projeto
2. Consulte [RELEASE_NOTES_COMPLETE.md](./RELEASE_NOTES_COMPLETE.md) para features
3. Veja exemplos em [EXEMPLO_OUTPUT_MODELOS.md](./EXEMPLO_OUTPUT_MODELOS.md)

---

## Contribuindo

Ao contribuir com documentação:
1. Mantenha referências científicas atualizadas
2. Use formato consistente (Markdown)
3. Adicione links para papers (arXiv/DOI)
4. Atualize este índice quando criar novos documentos

---

**Última atualização**: 2026-04-07  
**Versão**: 2.0 (RAG BDD-Specific)
