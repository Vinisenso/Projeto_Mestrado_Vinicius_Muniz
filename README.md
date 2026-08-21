# Projeto Mestrado — Vinícius Consentino Muniz

Modelos de lot sizing multi-máquina com configuração flexível (chain e flex) resolvidos via SAA (Sample Average Approximation) com avaliação out-of-sample.

---

## Requisitos

| Componente | Versão mínima | Observação |
|---|---|---|
| Python | 3.14 | [python.org/downloads](https://www.python.org/downloads/) |
| Poetry | 2.0 | Gerenciador de dependências |
| Gurobi | 11.0 | Requer licença válida |

> **Nota:** o projeto também roda com o solver **HiGHS** (open-source, sem licença), útil para testes de instalação.

---

## Instalação

### 1. Clonar o repositório

```bash
git clone <url-do-repositorio>
cd Projeto_Mestrado_Vinicius_Muniz
```

### 2. Instalar Poetry

```bash
pip install poetry
```

### 3. Instalar dependências

```bash
poetry install
```

O ambiente virtual é criado dentro da pasta do projeto (`.venv/`), conforme configurado em `poetry.toml`.

### 4. Verificar a instalação (HiGHS, sem licença)

```bash
poetry run python -c "
from proj.models import model_chain
from proj.data import make_dummy_data
data = make_dummy_data()
model, v = model_chain.build(data, solver='highs')
model.optimize()
print('Instalação OK')
"
```

---

## Configuração do Gurobi

### Instalar o Gurobi

Baixe o instalador em [gurobi.com/downloads](https://www.gurobi.com/downloads/) e instale na máquina. Anote o caminho de instalação (ex.: `C:\gurobi1301\win64` no Windows ou `/opt/gurobi1301/linux64` no Linux).

### Configurar a licença

Escolha o tipo de licença disponível:

**Licença acadêmica (Named-User)**
Gerada em [portal.gurobi.com](https://portal.gurobi.com). Após gerar, execute:
```bash
grbgetkey <sua-chave>
```
O arquivo `gurobi.lic` é salvo automaticamente em `~/.gurobi/` (Linux/Mac) ou `C:\Users\{usuario}\` (Windows).

**Licença WLS (Web License Service)**
Salve o arquivo `gurobi.lic` fornecido pela Gurobi em `~/.gurobi/`. Requer conexão com a internet no momento de uso.

**Licença de rede (Token Server)**
Configure a variável de ambiente `GRB_LICENSE_FILE` apontando para o arquivo de licença do servidor:
```bash
export GRB_LICENSE_FILE=/caminho/para/gurobi.lic   # Linux/Mac
set GRB_LICENSE_FILE=C:\caminho\para\gurobi.lic     # Windows
```

### Verificar a licença

```bash
poetry run python -c "import gurobipy; gurobipy.Model(); print('Licença Gurobi OK')"
```

### Configurar o caminho do Gurobi no experimento

No arquivo `notebooks/running_experiments.py`, ajuste a linha:

```python
os.environ["GUROBI_HOME"] = r"C:\gurobi1301\win64"
```

Substitua pelo caminho de instalação do Gurobi na sua máquina. Alternativamente, defina `GUROBI_HOME` como variável de ambiente do sistema e remova essa linha do script.

---

## Estrutura do projeto

```
Projeto_Mestrado_Vinicius_Muniz/
├── data/
│   ├── raw/                    Instâncias originais de Trigeiro (1989) (.DAT)
│   └── processed/
│       └── loader.py           Leitura e pré-processamento das instâncias
├── proj/
│   ├── models/                 Builders dos modelos (chain, flex, base)
│   ├── results/                Extratores de solução e métricas
│   └── experiments/            Runner, gerador de cenários, segundo estágio
├── experiments/                Saída gerada pelo experimento (criada ao rodar)
│   ├── progress.xlsx           Tabela de controle de execução
│   └── Exp_{instância}/
│       ├── scenarios/          Cenários de demanda gerados
│       └── results/            Métricas e primeiros estágios por K
├── notebooks/
│   └── running_experiments.py  Script principal de execução
└── pyproject.toml
```

---

## Executando os experimentos

Abra `notebooks/running_experiments.py` e ajuste o bloco de configuração no topo:

```python
INSTANCES       = ["data/raw/F1.DAT", ...]   # instâncias a rodar
K_VALUES        = [2, 5, 10, 50]             # tamanhos do conjunto de treino
K_EVAL          = 100                         # cenários de avaliação out-of-sample
SOLVER          = "gurobi"                    # "gurobi" ou "highs"
CAP_VALUES      = [140, 100, 60]             # capacidades por máquina a testar
FMAX_METHODS    = ["1.5n", "2n", "n2"]       # métodos de cálculo do orçamento Fmax
USE_TIME_LIMIT  = False                       # True para ativar limite de tempo
TIME_LIMIT_MIN  = 120                         # limite em minutos (se USE_TIME_LIMIT=True)
```

Em seguida, execute:

```bash
poetry run python notebooks/running_experiments.py
```

### Retomada automática

O script lê `experiments/progress.xlsx` ao iniciar e pula automaticamente as combinações já concluídas. Para reiniciar do zero, apague ou renomeie esse arquivo.

### Saída gerada

Para cada combinação `(instância, Cap, Fmax, K, modelo)`:

```
experiments/Exp_F1/results/K5_results/
├── two_stage/
│   ├── F1_C60_FMax9_chain_metrics.csv       métricas da SAA
│   └── F1_C60_FMax9_chain_first_stage.csv   solução de primeiro estágio
└── evaluation/
    ├── F1_C60_FMax9_chain_scenario_0.csv    métrica por cenário de avaliação
    ├── ...
    └── F1_C60_FMax9_chain_summary.csv       resumo agregado
```

---

## Solvers disponíveis

| Solver | Configuração | Observação |
|---|---|---|
| `"gurobi"` | Requer instalação e licença | Recomendado para os experimentos |
| `"highs"` | Incluído nas dependências | Sem licença, útil para testes |

Para trocar de solver, altere `SOLVER` no bloco de configuração do script.
