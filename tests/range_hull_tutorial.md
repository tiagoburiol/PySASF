# Teste de faixa e envoltório convexo

Este tutorial explica o script `range_hull_test.py`. O script verifica se os
**alvos** (amostras de sedimento) podem ser explicados como uma mistura das
**fontes** (amostras de solo das áreas que geram sedimento). Isso deve ser
checado **antes** de calcular proporções com o PySASF.

## 1. Conceitos

### Fontes e alvos
- **Fontes** (no exemplo, `C`, `E` e `L`): amostras de solo de cada tipo de área
  que pode gerar sedimento. Cada tipo tem uma "assinatura" química própria
  (Fe, Mn, Cu, Zn, Ca, K, P).
- **Alvos** (`Target 1` ... `Target 24`, chamados de `Y` no PySASF): amostras de
  sedimento coletadas no rio. A pergunta é: que fração de cada alvo veio de cada
  fonte?

### O modelo de mistura
O PySASF supõe que cada alvo é uma mistura das fontes:

```
alvo = p_C · C + p_E · E + p_L · L,   com p_C + p_E + p_L = 1  e  p >= 0
```

Isso é uma **média ponderada**, e uma média ponderada fica sempre entre o menor
e o maior valor que entra nela. Misturar água a 20 °C com água a 60 °C dá
qualquer temperatura entre 20 e 60, mas nunca 80.

Por isso um alvo com mais Cu do que **qualquer** fonte não pode ser explicado
pelo modelo. Para "fechar" a conta seriam necessárias proporções negativas ou
maiores que 100%, o que não tem sentido físico.

### Por que um alvo sai da faixa?
1. **Traçador não conservativo:** o elemento muda entre a fonte e o rio. Cu, K
   e P se ligam a partículas finas e à matéria orgânica, e o sedimento em
   suspensão é mais fino que o solo de origem. Por isso fica **enriquecido**.
2. **Fonte não amostrada:** alguma área contribui com sedimento, mas não está
   no banco de dados.
3. **Amostragem insuficiente das fontes:** a variabilidade real não foi captada.
4. **Erro analítico ou de digitação.**

## 2. Os três testes do script

### 2.1 Teste de faixa (*range test* / *bracket test*)
Para cada traçador, verifica se o valor do alvo está entre o **mínimo e o máximo
das amostras das fontes**. A opção `--tolerance` (padrão 0.1) repete o teste
alargando a faixa em 10% da amplitude, para não descartar casos que estão só
um pouco fora.

É um teste **necessário, mas não suficiente**: um alvo pode passar em cada
traçador separadamente e ainda assim ser impossível de explicar quando os
traçadores são considerados juntos.

### 2.2 Teste do envoltório convexo
Com vários traçadores, cada amostra é um ponto num espaço de várias dimensões
(uma por traçador). As misturas possíveis das fontes formam uma região "cheia"
chamada **envoltório convexo**. Em 2D, é o polígono formado por um elástico
esticado em volta dos pontos das fontes.

O alvo só pode ser explicado se estiver **dentro** dessa região. O script
verifica isso resolvendo um problema de programação linear (`scipy.optimize.linprog`):

> Existem pesos `w_i >= 0`, com soma 1, tais que `Σ w_i · fonte_i = alvo`?

Se existirem, o alvo está dentro. O teste usa as **amostras individuais** das
fontes, e não só as médias. Por isso é generoso: considera toda a
variabilidade medida.

Exemplo em 2D (Mn × Ca):

```
   Ca
    |        x  <- alvo fora: nenhuma mistura das fontes chega aqui
    |    .-----.
    |   /  o    \     o = alvo dentro do envoltório
    |  .  fontes .
    |   \_______/
    +------------------ Mn
```

### 2.3 Desvio em relação às médias das fontes
O modelo de 3 fontes trabalha com as **médias** de C, E e L. Para cada alvo, o
script encontra as proporções (≥ 0, soma 1) que melhor reproduzem o alvo e
mede o erro que sobra. O erro é dado em **desvios-padrão por traçador**, com os
traçadores padronizados pelas fontes.

- Erro de cerca de 0.5 ou menos: o alvo é bem explicado pela mistura.
- Erro acima de 1–2: o modelo está sendo forçado. As proporções resultantes são
  só o "menos pior" possível.

## 3. Como rodar

Da raiz do projeto ou da pasta `tests`:

```bash
python tests/range_hull_test.py                                  # arvorezinha_database.xlsx
python tests/range_hull_test.py ../data/guapore_database.xlsx    # outro arquivo
python tests/range_hull_test.py --tracers Mn Ca P                # um subconjunto de traçadores
python tests/range_hull_test.py --tolerance 0.2                  # tolerância de 20%
```

O arquivo pode ser `.xlsx` ou `.csv`. No CSV, valores com separador de milhar,
como `1,599.63`, são lidos corretamente. Para o script funcionar, o arquivo
precisa ter:
- uma coluna `landuse` com o grupo de cada amostra;
- alvos identificados por um nome que começa com `Target` (prefixo alterável
  com `--target-prefix`);
- as demais colunas com os traçadores.

Sem `--tracers`, o teste do envoltório roda com todos os traçadores e com os
que passaram no teste de faixa.

## 4. Resultados para Arvorezinha (C9 E9 L20 Y24)

### Teste de faixa

| Traçador | Alvos fora | Com 10% de tolerância |
|---|---|---|
| **Cu** | **16** | 14 |
| **K** | **9** | 6 |
| Ca | 5 | 3 |
| Fe | 3 | 0 |
| P | 1 | 1 |
| Mn | 0 | 0 |
| Zn | 0 | 0 |

- Só `Target 11` e `Target 18` passam em todos os traçadores.
- Em Cu e K os alvos ficam sempre **acima** das fontes, nunca abaixo. É o padrão
  de enriquecimento no sedimento fino (traçador não conservativo).

### Envoltório convexo

| Traçadores | Alvos dentro |
|---|---|
| Todos os 7 | **0 / 24** |
| Sem Cu (Fe, Mn, Zn, Ca, K, P) | 0 / 24 |
| Sem Cu e K (Fe, Mn, Zn, Ca, P) | 0 / 24 |
| Mn, Zn, Ca, P | 2 / 24 |
| Mn, Ca, P | 3 / 24 |
| Mn, P | 12 / 24 |
| Mn, Zn | 17 / 24 |

- Com todos os traçadores, **nenhum alvo** pode ser explicado exatamente pelas
  fontes.
- `Target 11` e `Target 18` passam no teste de faixa, mas ficam **fora** do
  envoltório. Isso mostra por que o teste de faixa sozinho não basta.
- Mesmo sem Cu e K, quase nenhum alvo entra. O motivo provável é a combinação
  de **P alto com Ca alto** nos alvos. L é a fonte com mais P, mas tem Ca
  moderado. O Ca alto aparece em amostras de C, que têm pouco P. Nenhuma
  mistura reproduz os dois altos ao mesmo tempo.

### Desvio em relação às médias
- Com todos os traçadores: mediana de **1.78** desvios-padrão (máximo 3.44, `Target 23`).
- Só com Mn e Zn: mediana de 0.69. Mas o Zn não separa as fontes
  (Kruskal-Wallis p = 0.17), e 2 traçadores para 3 fontes deixam o problema no
  limite.

## 5. O que fazer com esses resultados

1. **Remover traçadores claramente não conservativos.** Aqui, Cu e K.
2. **Investigar Ca e P.** Se houver dados de granulometria ou de carbono
   orgânico, aplique correção de tamanho de partícula ou de matéria orgânica
   antes de repetir o teste.
3. **Rever as fontes.** Pode existir uma fonte não amostrada rica em Ca e P.
4. **Combinar com a discriminação entre fontes.** Um bom traçador precisa passar
   no teste de faixa **e** separar as fontes (por exemplo, Kruskal-Wallis
   p < 0.05). Em Arvorezinha, Mn, Ca, K, P e Cu discriminam, e Fe e Zn não.
5. Depois de escolher os traçadores, rode o script de novo com `--tracers` e só
   então calcule as proporções no PySASF.
