# Consumer Risk Mapping from 3.6 Million Product Reviews

Finds which product issues deserve attention first, by grouping reviews by meaning and ranking each group by risk. Built by team **Koding Muda Nusantara** for the Fesmaro 2026 Big Data Competition.

![Map of review clusters, labelled with their top keywords](assets/topology-map.png)

## Results

**Sentiment models.** Each model was fine-tuned on 25,000 reviews and tested on 500,000 held-out reviews.

| Model | Accuracy |
| --- | ---: |
| MiniLM | 0.9218 |
| DistilBERT | 0.9303 |
| BERT | 0.9389 |
| RoBERTa | 0.9529 |
| **ModernBERT** | **0.9561** |

**Clusters.** HDBSCAN found 548 groups of reviews. It left 56.9% of reviews unassigned as noise, so the risk ranking describes the remaining 43.1%.

**Emerging issues.** Small, dense clusters can be an early sign of a new problem. One example is a group of 320 reviews about HDMI cables and signal, 73% of them negative.

![Cluster density against size, and the densest small clusters](assets/emerging-issues.png)

## Approach

```mermaid
flowchart LR
    A[3.6M reviews] --> B[Sentiment<br>ModernBERT]
    A --> C[Embeddings<br>MiniLM, 384-D]
    C --> D[UMAP<br>5-D]
    D --> E[HDBSCAN<br>clusters]
    E --> F[Keywords<br>c-TF-IDF]
    B --> G[Risk score<br>per cluster]
    F --> G
```

Each cluster gets a risk score based on its share of negative reviews and its density: High from 0.70, Medium from 0.50, and Low below that. The notebook also links related clusters in a graph and finds reviews that sit between two issues.

## Run it

The notebook was run in Google Colab with a GPU.

1. Open `Fesmaro (5).ipynb` in Colab and select a GPU runtime.
2. Set `PATH` to your copy of the dataset. It is not included in this repository.
3. Run the cells in order. UMAP uses the GPU version from RAPIDS cuML.

The dataset is a CSV without a header, with three columns: label (`1` negative, `2` positive), title, and review.

## References

- [Sentence-BERT](https://arxiv.org/abs/1908.10084), Reimers and Gurevych, 2019
- [UMAP](https://arxiv.org/abs/1802.03426), McInnes et al., 2018
- [HDBSCAN](https://link.springer.com/chapter/10.1007/978-3-642-37456-2_14), Campello et al., 2013
