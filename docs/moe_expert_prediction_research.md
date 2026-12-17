# Prédiction, préchargement et cache des experts MoE pour Athena

**Date :** 17 décembre 2026  
**Contexte :** Athena (`/path/to/dev/athena`), déploiement 2 × Strix Halo (`leader` + `peer`) de `DeepSeek-V4.1-Flash-1214`, architecture CED/CSA2/Engram/DSpark.  
**Contrainte principale :** toutes les optimisations doivent rester **lossless** (pas de quantification approximative, pas de changement du routage, pas de substitution d'experts, DSpark vérifié exactement à `temperature=1.0`, `top_p=1.0`).

---

## 1. Résumé exécutif

1. **Prédire la couche suivante (`n+1`) est réaliste et peu coûteux.**
   - Le *router lens* (appliquer le routeur natif de la couche `L+1` à l'état caché de la couche `L`) est la méthode la plus simple et sans entraînement.
   - Littérature : ~83 % des experts de la couche suivante récupérés sans entraînement (77–89 % sur 6 modèles supplémentaires, arXiv:2612.13265).
   - Mesure live sur DeepSeek-V4.1-Flash (Athena, décodage DSpark) : **r@6 = 0,724** (4,34 experts sur 6), top-1 prédit dans le top-6 réel **72,1 %** du temps, top-1 exact 59,0 %.
   - La précision dépend fortement de la couche : faible au début et autour de L15–L16 (~0,40–0,51), forte en profondeur (~0,86–0,90 pour L29–L35, 0,78 en L39) → **préchargement ciblé par couche** obligatoire.
2. **Au-delà de `n+1`, ne pas prédire le pas exact trop loin.**
   - Plafond de prédictibilité : médiane ~0,90 à 1 token, ~0,18 à 64 tokens ; mémoire de routage 6,9–15,5 pas.
   - La prédiction d'un expert *dans une fenêtre de 16–64 tokens* reste très fiable (plafond 0,89–0,96) et correspond exactement au besoin d'un cache/éviction.
3. **Le plus gros gain restant sur Athena est probablement l'éviction/admission, pas le prefetch profond.**
   - Sur notre trace, la carte `ds41-pop-eu.f32` donne 2471 misses hors-ligne vs 3607 pour l'ancienne carte `ds41-pop-fr-en-multicode.f32` (−31,5 %), et le cache eu a été validé en live.
   - En conversation longue (12 tours, 256 tokens/tour), le cache plein réintroduit **47–79 rereads/tour** et 4–12 `pf_rereads/tour`.
   - Le papier arXiv:2611.15842 montre qu'une éviction **farthest-future** (sans changer le routage) fait **2,1× moins de copies que LRU**, à qualité identique, et que **16 tokens de lookahead récupèrent 96 %** de cette réduction (les compteurs du passé seulement 27 %).
4. **Les fenêtres de calcul sont courtes par rapport aux lectures SSD.**
   - Expert Athena : 17,93 Mo (MXFP4), bande passante SSD locale ~2,2 GB/s → ~8 ms/expert.
   - SSD-LLaMA (arXiv:2609.18110) confirme qu'en général seule une faible fraction (~5 % pour GLM5.2) du temps de transfert SSD est masquable derrière le calcul : **réduire les lectures** (préchargement, admission, éviction) est plus rentable que le prefetch profond.
5. **DSpark est un levier spécifique Athena.**
   - Le drafter DSpark fournit 5 positions de draft en parallèle + une **confidence head** par position (arXiv:2607.05147).
   - Pistes lossless : utiliser la confidence/prefix survival pour choisir la longueur de vérification `K` (SpecPilot) et le budget de prefetch, et utiliser les hidden states du draft pour prédire les experts cibles du bloc de vérification (style SP-MoE), sans modifier la vérification exacte.
6. **Systèmes 2 machines / Thunderbolt / NVMe.**
   - Notre transport TCP sur `thunderbolt0` (33–90 µs pour 20–60 Ko, ~2,1 GB/s gros transferts) est bien meilleur que les pièges Thunderbolt documentés sur macOS par MiniMesh (arXiv:2612.03838).
   - MiniMesh avertit cependant sur le **shift de routage préfill → decode** (préfill Top-16 ne couvre que ~28,6 % des dispatchs decode par prompt dans leur mesure) et sur les **périodes d'inactivité GPU** (DVFS) ; notre admission prefill doit rester sélective et validée sur traces réelles.
   - Pistes système : cache pair-à-pair (Harvest arXiv:2602.00328, DWDP arXiv:2604.01621), pipelines NVMe (SSD-LLaMA arXiv:2609.18110, Dual-Blade arXiv:2604.26557), layout KV plat sur SSD (arXiv:2610.38355).
7. **Papiers DeepSeek-V4/V4.1 directement utiles :**
   - arXiv:2606.19348 (DeepSeek-V4) ;
   - arXiv:2609.19969 (**DeepSeek-V4.1-Flash**, notre modèle : CED 20+20 couches, CSA2, KV FP4 890 B/token, SWA Bounded Replay, Engram 196 B aux couches 1 et 14, DSpark 3 blocs) ;
   - arXiv:2601.07372 (Engram) ;
   - arXiv:2607.05147 (DSpark).
8. **Méthodologie d'évaluation :** utiliser un replay **event-atomic** (arXiv:2608.07911 montre que le replay séquentiel gonfle les politiques de récence de 27–29 % et peut inverser le classement), des conversations distinctes (pas de prompt rejoué), `temperature=1.0`, `top_p=1.0`, et suivre lectures/misses/rereads/tok/s.

---

## 2. État actuel d'Athena et contraintes

### 2.1 Matériel et modèle

- **2 machines** : `leader` (leader, `<ip>`) + `peer` (peer, `<ip>`).
- Lien : `thunderbolt0` (`<ip>/24`) ; seul `thunderbolt0` est UP ; `thunderbolt1` DOWN.
- Transport actif : **TCP** (`--transport tcp`) ; 20–60 Ko échangés en ~33–90 µs ; gros transferts ~2,1 GB/s (vs ~0,3 ms de relais USB4).
- RAM physique = limite dure du cache : GTT ~123 GB / 133,14 GB quand cache ~6016 ; `MemAvailable` ~5–6 GB sans poids SP, ~1,4 GB avec poids SP cachés ; `ATHENA_MIN_FREE_GB=5.5`.
- Modèle : **DeepSeek-V4.1-Flash-1214**, 40 couches, hidden 5120, **384 experts routés**, top-6 + 1 shared expert, `moe_inter=2304`, `scoring_func=sqrtsoftplus`, `topk_method=noaux_tc`, `routed_scaling_factor=1.5`, `norm_topk_prob=true`.
- Experts : ~15 360 au total ; ~17,93 Mo/expert (MXFP4) ; cache max ~6016 experts/rang (`--cache-gb 106`) ; préchargement 5482 experts/rang (`--preload-gb 96`).
- Split strict : `common.athena` (~216,4 GB) + `experts_rank0.bin` (~144,75 GB, 8113 records) / `experts_rank1.bin` (~129,3 GB, 7247 records), `_strict_owners=True`.
- Engram : accès centralisé sur rang 0 en mode 2 machines, lignes transférées au pair (bit-exact) ; cache de lignes désactivé par défaut (`ATHENA_ENGRAM_ROW_CACHE=0`, opt-in).
- DSpark activé (`--dspark --max-batch 4`).

### 2.2 Configuration de service active

`/path/to/llama-swap.yaml` (service `deepseek-v4.1-flash-1214:off`) :

```yaml
env ATHENA_PRELOAD_MAP=ds41-pop-eu.f32 ATHENA_PREFILL_ADMIT=512 \
    ATHENA_COLD_R0_RATIO=0.65 ATHENA_MIN_FREE_GB=5.5
--host 127.0.0.1 --port ${PORT}
--two-machines --peer <ip> --transport tcp
--dspark --max-batch 4 --cache-gb 106 --preload-gb 96
--weights /path/to/models/DeepSeek-V4.1-Flash-1214-split/run
```

- `ATHENA_TRACE_DIR` retiré après collecte ; `ATHENA_PRED_PROBE` retiré après le sondage router-lens.
- Dernier état sain vérifié : `/health` `status=ok`, DSpark actif, `rereads=0`, cache 5627/6053 après une petite requête.
- URL OpenAI-compatible : `http://<ip>:8080/v1`.

### 2.3 Contraintes de test

- **Pas de benchmark sur prompts répétés** (l'utilisateur l'a explicitement demandé deux fois).
- **Pas d'optimisation en greedy** : utiliser `temperature=1.0`, `top_p=1.0`.
- Conversations **multi-tours distinctes** ; ne pas rejouer le même prompt.
- Lossless : pas de quantification lossy, pas de routage modifié, pas de substitution d'experts, vérification DSpark exacte.
- Les poids préchargés et paramètres de prédiction doivent être des **settings** (env/CLI), pas des constantes machine.

---

## 3. Travaux et mesures déjà réalisés sur Athena

### 3.1 Commits clés

| Commit | Contenu |
|---|---|
| `0e577d9` | Engram rang 0-shared row fetch, lookups batchés/dédupliqués, 64 workers, `ATHENA_PRELOAD_MAP`, stats `/health` |
| `5094d4f` | Prefill batché de continuation sur préfixe caché (`CMD_PREFILL_CONT`, `continue_native_prefill()`, N≤64, `ATHENA_PREFILL_CONT_MAX`), timings réels SpecPilot, stats `/health` |
| `a61a461` | Admission prédictive des experts au prefill, éviction LFU-LRU échantillonnée, compteurs read/reuse, timers `gpu_wait/net` |
| `844198e` | Trace d'accès experts gatée par env (`ATHENA_TRACE_DIR`), off par défaut |
| `49a2c58` | Sonde de prédiction `n+1` (router lens vs gate-in) dans `VerifyRunner`, gatée par `ATHENA_PRED_PROBE`, off par défaut |

### 3.2 Trace d'accès experts et simulations hors-ligne

Fichiers : `/tmp/trace_local/rank0.jsonl` et `rank1.jsonl` (collectés avec `ATHENA_TRACE_DIR=/tmp/trace`, ~20 500 événements par nœud, 40 couches, 384 experts, top-6). Scripts : `/tmp/sim_cache.py`, `/tmp/sim2.py`, `/tmp/sim3.py`, `/tmp/test_maps.py`, `/tmp/test_maps2.py`.

#### 3.2.1 Comparaison des cartes de préchargement

Simulation hors-ligne, capacité 6016, préchargement 5482, politique d'éviction courante (total des misses experts sur la trace) :

| Carte de préchargement | Misses totaux |
|---|---:|
| `ds41-pop-fr-en-multicode.f32` (ancienne) | 3607 |
| `ds41-pop-fr-en-code.f32` | 3456 |
| `ds41-pop.f32` (global) | 2989 |
| **`ds41-pop-eu.f32`** | **2471** |

- Gain : **−31,5 %** de lectures d'experts avec `ds41-pop-eu.f32`.
- Les blends (`eu` + code ou `eu` + global) sont moins bons que `eu` pur sur cette trace (ex. `eu+0.1 code` = 2755, `eu+0.1 global` = 2520).
- Les traces sont françaises + un prompt de développement logiciel : biais synthétique ; à recalibrer sur le trafic réel OpenCode (FR + code).

#### 3.2.2 Politiques d'éviction / admission testées hors-ligne

- Belady (oracle futur) sur configuration testée : rank0 1565, rank1 1109 misses.
- LRU / LFU-LRU courant : rank0 2191, rank1 1416 (selon configuration de préchargement testée ; les valeurs ne sont pas directement comparables à la carte `eu` qui change le set initial).
- Politiques testées et rejetées : bypass/ghost admission, 2-hit, etc. (plus mauvaises).
- LFU observable : ~2185, quasi identique au LFU-LRU échantillonné.
- Oracle future-preload : rank0 329, rank1 0 (montre un gros potentiel de prédiction du futur).

#### 3.2.3 Admission prefill

Sur la trace avec prompt long (prefill SP) :
- rank0 : 276 experts froids admis, **108 réutilisés plus tard (39 %)** ;
- rank1 : 159 admis, **55 réutilisés (35 %)** ;
- taux de réutilisation par nombre de tokens du prompt : 31 % pour `count=1` → **74 % pour `count≥5`**.
→ Justifie `ATHENA_PREFILL_ADMIT=512` et le classement par comptage de tokens, mais suggère aussi de tester une admission guidée par fenêtre/prédiction.

#### 3.2.4 Prédiction par tables expert→expert (test ST-MoE sur notre trace)

Notre trace ne contient que les experts possédés par chaque rang ; split temporel 70/30 sur les groupes de décodage (437 groupes rank0, 464 rank1) :

| Méthode | Recall rank0 | Recall rank1 |
|---|---:|---:|
| Popularité statique top-6 | 33,5 % | 33,8 % |
| CCT seule (budget ~1×) | 36,2 % | 36,3 % |
| CCT + table d'historique (budget ~1×) | 38,9 % | 40,0 % |
| CCT + historique, seuil permissif | 57,9 % (1,78× sur-prédiction) | 58,8 % (1,81×) |
| Récurrence temporelle same-layer (pas précédent, set complet) | 40,7 % | 40,6 % |

- Le chevauchement **même ID** entre couches adjacentes est ~2,5 % (proche du hasard) : les tables doivent apprendre des co-activations `e → f`, pas juste réutiliser l'ID.
- Conclusion : les tables d'experts seules restent loin d'un prédicteur sur hidden state/router ; le router lens est préférable.

### 3.3 Validations live

#### 3.3.1 Conversations courtes avec `ds41-pop-eu.f32` (6 tours distincts, 96 tok/tour, temp=1.0 / top_p=1.0)

| Conversation | Tour | Cache préfixe | Prefill | Décodage | Lectures | Misses | Rereads |
|---|---:|---:|---:|---:|---:|---:|---:|
| Musique | 1 | 0 | 2,19 s | 13,7 tok/s | 10,50 GB | 261 | 0 |
| Musique | 2 | 142/162 | 1,15 s | 16,2 tok/s | 5,92 GB | 133 | 0 |
| Musique | 3 | 258/277 | **0,52 s** | 18,4 tok/s | 3,38 GB | 83 | 0 |
| Cybersécurité | 1 | 0 | 1,04 s | 16,9 tok/s | 5,94 GB | 165 | 0 |
| Cybersécurité | 2 | 138/157 | **0,48 s** | 19,5 tok/s | 3,07 GB | 80 | 0 |
| Cybersécurité | 3 | 253/279 | 0,60 s | 21,2 tok/s | 3,32 GB | 86 | 0 |

- `rereads=0`, `pf_rereads=0` sur tous les tours.
- Prefill suffixe ~0,48–0,60 s ; jusqu'à 21 tok/s en fin de conversation.

#### 3.3.2 Conversation longue (12 tours distincts, 256 tokens/tour, temp=1.0 / top_p=1.0)

| Tour | ptok | ctok | cached | prefill | tok/s | lectures | misses | rereads | pf_keys | pf_rereads |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 273 | 256 | 0 | 2914 ms | 19,22 | 12,66 GB | 348 | 126 | 173 | 74 |
| 2 | 560 | 256 | 529 | 466 ms | 20,05 | 4,59 GB | 130 | 53 | 0 | 7 |
| 3 | 842 | 256 | 816 | 418 ms | 20,60 | 4,59 GB | 118 | 60 | 0 | 4 |
| 4 | 1120 | 256 | 841 | 2076 ms | 20,64 | 4,34 GB | 126 | 47 | 0 | 5 |
| 5 | 1404 | 256 | 1119 | 2196 ms | 20,05 | 4,55 GB | 139 | 77 | 0 | 12 |
| 6 | 1690 | 256 | 1660 | 473 ms | 17,69 | 5,75 GB | 150 | 75 | 0 | 7 |
| 7 | 1977 | 256 | 1689 | 2228 ms | 19,31 | 6,07 GB | 165 | 79 | 0 | 11 |
| 8 | 2260 | 256 | 2233 | 484 ms | 20,19 | 3,99 GB | 110 | 62 | 0 | 10 |
| 9 | 2541 | 256 | 2516 | 390 ms | 20,62 | 3,91 GB | 110 | 55 | 0 | 8 |
| 10 | 2828 | 256 | 2797 | 425 ms | 20,38 | 4,17 GB | 126 | 74 | 0 | 12 |
| 11 | 3109 | 256 | 3084 | 394 ms | 20,01 | 3,30 GB | 93 | 49 | 0 | 8 |
| 12 | 3395 | 256 | 3365 | 466 ms | 19,82 | 3,83 GB | 114 | 67 | 0 | 9 |

- Débit stable ~19–21 tok/s ; prefill suffixe souvent ~0,4–0,5 s (mais quelques tours à 2,1–2,3 s, probablement liés au dépassement de capacité/KV ou évaluation complète).
- **Le cache plein introduit 47–79 rereads/tour** et 4–12 `pf_rereads/tour` : c'est la motivation principale pour une éviction future-aware et/ou une politique de protection des experts de la passe courante.
- Après cette campagne, `/health` cumulé : hits 676778, misses 4204, size 6016/max 6053, unique_reads 3294, **rereads 910**, pf_keys 420, pf_rereads 172, pf_hits 4631.

### 3.4 Sonde router-lens `n+1` (commit `49a2c58`)

Implémentation : dans `models/deepseek_v41/verify.py`, classe `VerifyRunner`, activée par `ATHENA_PRED_PROBE=1` (off par défaut). À chaque couche `L`, après le calcul du routage réel de la couche `L` :

1. **Router lens** : `RMSNorm_{ffn_norm, L+1}(x_L)` → `W_gate_{L+1}` → scoring natif `sqrt(softplus) + bias` via `k_router_top6_batch` (le tout sur `x = pré-FFN residual` de la couche `L`).
2. **Gate-in (FATE)** : `xn_L` (entrée normalisée du routeur courant) passée directement dans `W_gate_{L+1}` → `k_router_top6_batch`.

Aucun effet sur le routage/outputs : la sonde lit seulement les tenseurs et compare les prédictions au top-6 réel de la couche suivante.

**Campagne live** : conversation botanique distincte en français (2 requêtes, 32 + 77 tokens générés, temp=1.0, top_p=1.0), **40 appels verify**, **4 641 paires token-couche** :

| Variante | r@1 | r@2 | r@4 | r@6 | top1 exact | top1 dans top6 | top6 set identique |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Router lens** | 0,120 | 0,242 | 0,482 | **0,724** | 0,590 | 0,721 | 0,140 |
| Gate-in | 0,120 | 0,242 | 0,482 | 0,723 | 0,588 | 0,721 | 0,139 |

- Recall@6 = 0,724 signifie que le top-6 prédit contient en moyenne **4,34 des 6 experts réels**.
- r@1 = 0,120 = top-1 prédit dans le top-6 réel 72 % du temps (divisé par 6).
- Le gate-in simple fait quasiment aussi bien (écart 0,1 point) : la normalisation par le `ffn_norm` cible n'apporte qu'un gain marginal sur ce modèle.

**Précision par couche (r@6, router lens / gate-in)** :

| Couche | r@6 lens/gate | Couche | r@6 lens/gate | Couche | r@6 lens/gate |
|---:|---:|---:|---:|---:|---:|
| 1 | 0,40/0,41 | 14 | 0,59/0,58 | 27 | 0,79/0,79 |
| 2 | 0,48/0,48 | 15 | 0,43/0,43 | 28 | 0,76/0,76 |
| 3 | 0,58/0,58 | 16 | 0,51/0,50 | 29 | 0,86/0,86 |
| 4 | 0,67/0,67 | 17 | 0,77/0,76 | 30 | 0,88/0,88 |
| 5 | 0,68/0,68 | 18 | 0,80/0,80 | 31 | 0,88/0,88 |
| 6 | 0,56/0,56 | 19 | 0,61/0,61 | 32 | 0,87/0,86 |
| 7 | 0,66/0,65 | 20 | 0,73/0,73 | 33 | 0,87/0,87 |
| 8 | 0,66/0,66 | 21 | 0,78/0,78 | 34 | 0,90/0,90 |
| 9 | 0,74/0,73 | 22 | 0,84/0,84 | 35 | 0,87/0,87 |
| 10 | 0,71/0,71 | 23 | 0,76/0,76 | 36 | 0,80/0,80 |
| 11 | 0,77/0,77 | 24 | 0,69/0,69 | 37 | 0,81/0,81 |
| 12 | 0,75/0,75 | 25 | 0,68/0,68 | 38 | 0,86/0,86 |
| 13 | 0,75/0,74 | 26 | 0,72/0,72 | 39 | 0,78/0,78 |

- Profil conforme à la littérature : couches précoces plus difficiles, creux autour de L15–L16, couches profondes très prédictibles.
- Le service a ensuite été remis avec `ATHENA_PRED_PROBE` retiré, relancé proprement, `/health` OK (`rereads=0`).
- Le code de la sonde reste dans le repo (off par défaut) pour collecter d'autres régimes (préfill, multi-slot, etc. — actuellement seule la voie `VerifyRunner` est instrumentée).

### 3.5 Campagne de tests live et optimisations validées (17 déc. 2026)

#### 3.5.1 Plafond matériel mesuré (2 × Strix Halo, lossless)
- Poids denses par rang (40 couches) : `3,961 GB` + LM head BF16 : `0,662 GB` = **`4,623 GB` partagés** ; 1 expert routé MXFP4 = `18,80 MB`.
- Plancher DRAM (`÷ 242 GB/s` mesuré sur la machine du projet halo) : `K=1` = `6,879 GB` → `28,4 ms` (35,2 tok/s max) ; `K=4` (~15 exp/L) = `10,26 GB` → `42,4 ms` (plafond réaliste warm ~50–60 tok/s) ; `K=6` (~19 exp/L) = `11,84 GB` → `48,9 ms` (~60–70 tok/s).
- NVMe `O_DIRECT` 18 MB aléatoire mesuré sur ce cluster : `leader` (`YMTC PC41Q-2TB-B`) = **`3,76 ms` (`4,71 GB/s`)** à QD=1 (QD=2/4/8 plus lents : `4,09–4,33 ms`) ; `peer` (`KINGSTON OM8TAP42048K1-A00`) = **`4,66 ms` (`3,79 GB/s`)** à QD=1 (QD=2/4/8 : `5,10–5,27 ms`). Total NVMe cumulé = `8,50 GB/s`.

#### 3.5.2 Tests réfutants sur la prédiction froide (paradoxe du taux de base à 99,5 % de hit RAM)
Mesures live (`ATHENA_PRED_PROBE=1`, `temp=1.0`, `top_p=1.0`) sur les experts **froids propres au rang uniquement (`not in exp_cache`)** :

| Méthode testée | Précision froide | Rappel froid | Verdict |
|---|---:|---:|---|
| Router-lens `d=1` (`c@1` / `c@6`) | 17 % / 14 % | 8 % / 37 % | **Rejeté par défaut** (83–86 % de lectures NVMe gaspillées, recouvrement ≤1,1 ms) |
| Router-lens `d=1` votes ≥2 (`cv2`) | 45 % (`9/20`) | 5 % | Insuffisant (trop peu de couverture) |
| Router-lens `d=2 / 3 / 4` (`c@1`) | 8 % / 7 % / 3 % | 6 % / 5 % / 3 % | **Rejeté** (92–97 % de lectures gaspillées) |
| FATE seuil confiance `w >= 0.30` sur `L28+` | **100 %** (`3/3`) | 6 % (1,3 % global) | Précis mais couverture trop faible pour payer le surcoût GPU |
| SP-MoE (`dspark.x → gate_w[35..39]`) | **0 %** (`1/1141`) | 0–14 % | **Rejeté** (hidden state DSpark non aligné en zero-shot sur les gates cibles) |

#### 3.5.3 Optimisations lossless validées et déployées
1. **Transport `--transport usb4`** (2 rails `tbrelay` actifs) : `K=2 BOTH_WARM net` **`14,3 → 8,5 ms`** (`−5,8 ms/step`), `K=4 ANY_COLD` `−17,1 ms`.
2. **Prefetch Engram déterministe** (`model.py` + `verify.py`, couches 1 & 14 lancées avant la couche 0, bit-exact) : `engram` **`4,7–9,1 ms → 1,8–3,6 ms`** (`−55 %`).
3. **Indexer batché K-tokens + fast-path `comp_len <= 512`** (`verify.py`, 1 `g.finish()`/couche indexer au lieu de `K`) : `comp_idx` à `pos > 512` **`4,5–9,4 ms → 2,4–4,0 ms`** (`−55 %`).
4. **Hit-First Split-Launch MoE** (`model.py` + `verify.py`, 100 % bit-exact) : lance immédiatement les experts hits sur GPU pendant la lecture NVMe des misses de la même couche (0 mauvaise prédiction).
5. **Éviction `O(1)` `unhit_decay` + Least-Stale + `--preload-gb 104` + admission prefill équitable sur 40 couches** (`model.py`) : évince d'abord en `O(1)` les experts préchargés jamais touchés du moins populaire au plus populaire, puis LFU à décroissance exponentielle avec protection de la passe courante/précédente.
6. **`SpecPilot` monotone protégé des misses rank 1 + recherche binaire GPU `_gpu_pack_topk_rows`** (`dspark.py`, `model.py`, `batch.py`) : fallbacks `K=1` **`29 % → 3–8 %`**, fallbacks CPU top-k **`20 % → 1,5 %`**.
7. **Fix `parse_tool_calls` `.strip()`** (`chat.py`) : évite de casser le `RadixPrefixCache` sur les réponses sans tool calls.

#### 3.5.4 Benchmark 12 tours × 256 tokens (`temp=1.0, top_p=1.0`, conversations distinctes)

| Métrique | Contrôle bio (`tcp`, `lfu_lru`, `preload=96`) | **Stack optimisé météo (`usb4`, `unhit_decay`, `preload=104`, tout actif)** | Écart |
|---|---:|---:|---:|
| **Decode global tok/s** | 18,54 (moy. 18,61) | **20,78** (moy. **20,94**, pics **23,02**) | **+12,1 %** |
| **Prefill total (12 tours)** | 14,50 s | **10,58 s** | **−27,0 %** |
| **Temps total (prefill+decode)** | 180,2 s (17,05 global) | **158,4 s (19,39 global)** | **+13,7 %** |
| **Misses rang 0** | 2 125 | **1 788** | **−15,9 %** |
| **Rereads experts (12 tours)** | 33 | **9** (0 de T1 à T10) | **−72,7 %** |
| **Lectures NVMe cumulées** | 74,60 GB | **71,21 GB** | **−3,39 GB** |
| **`MemAvailable` fin de run** | 5,6 / 7,0 Go | **5,3 / 5,7 Go** (0 croissance swap) | Stable |

#### 3.5.5 Mode rapide opt-in (lossy, désactivé par défaut — flags explicites)
Strictement derrière des variables d'environnement (toutes à `0` / `1.0` par défaut, zéro impact sur la voie exacte) :
- `ATHENA_FAST_COLD_SKIP=1` (+ `ATHENA_FAST_COLD_MAX_W=2.0`, `ATHENA_FAST_COLD_MIN_HITS=0`, `ATHENA_FAST_COLD_RENORM=1`, `ATHENA_FAST_COLD_BG=1`) : saute les experts froids hors-RAM pendant le decode avec renormalisation locale des poids et préchauffage asynchrone en arrière-plan (`BG=1`).
- `ATHENA_FAST_SPEC_BOOST` (défaut `1.0` = Leviathan exact) + `ATHENA_DSPARK_PCUM` (défaut `0.12`) : boost optionnel d'acceptation spéculative restreint aux tokens plausibles du modèle cible (`p_d >= 0.05` et `p_d >= 0.25 * p_max`).

Mesures live (6 tours × 256 tokens, `temp=1.0, top_p=1.0`, conversations distinctes) :

| Profil | Flags | Decode global | Tour 1 (froid) | Lectures NVMe (6 tours) | Qualité observée |
|---|---|---:|---:|---:|---|
| **Lossless exact (défaut)** | *(aucun)* | `20,78 tok/s` | `17,09 tok/s` | ~46 GB | 100 % bit-exact |
| **Fast A (cold-skip + BG, DSpark exact)** | `ATHENA_FAST_COLD_SKIP=1 MIN_HITS=0 BG=1` | **`24,90 tok/s`** | **`26,27 tok/s` (+54 %)** | `47,7 GB` (0 stall decode) | Français technique propre (289 skips T1 → 108 T6, BG réchauffe le cache) |
| **Fast B (0 read decode + boost 1.8)** | `... BG=0 SPEC_BOOST=1.8 PCUM=0.05` | **`28,57 tok/s`** (pics `31,99`) | **`30,09 tok/s` (+76 %)** | **`16,7 GB` (−64 %)** | Coquilles orthographiques observées sans le garde-fou `p_d >= 0.25*p_max` (garde-fou ajouté ensuite) |

#### 3.5.6 Top-1 Teacher-Forcing (lossy vs exact, 192 positions à froid, `T=0.0` direct `:10001`)
3 prompts distincts (prose FR, code Python Dijkstra, physique relativiste), 64 tokens chacun, redémarrage à froid entre modes :

| Mode | Top-1 Teacher-Forcing | Prose FR | Code Python | Maths/Phys | Préfixe libre identique | Skips / BG warm |
|---|---:|---:|---:|---:|---:|---:|
| **EXACT (référence `step` vs `verify`)** | **99,48 %** (`191/192`) | 100,0 % | 100,0 % | 98,4 % | `64 / 64 / 64` | `0 / 0` |
| **FAST_A_SAFE** (`MAX_W=0.30 MIN_HITS=1 BG=1`) | **97,92 %** (`188/192`, `−1,56 pt`) | 98,4 % | 98,4 % | 96,9 % | `47 / 53 / 10` | `601 / 566` |
| **FAST_A** (`MIN_HITS=0 BG=1`) | **96,88 %** (`186/192`, `−2,60 pt`) | 100,0 % | 96,9 % | 93,8 % | `47 / 48 / 10` | `1 047 / 704` |
| **FAST_B_NOBG** (`MIN_HITS=0 BG=0`) | **95,83 %** (`184/192`, `−3,65 pt`) | 93,8 % | 96,9 % | 96,9 % | `1 / 15 / 15` | `8 162 / 0` |

#### 3.5.7 Dernière passe lossless (`gr_attn_full`, `dspark k_cap`, `cache=108/preload=106`, `pcum=0.08`)
- **Attention PM4 fusionnée (`gr_attn_full` dans `verify.py` via `k_rope_multi`)** : `attn` CPU **`2,5 ms → 0,60 ms`** (`−1,9 ms/step`, 100 % bit-exact : `191/192` Top-1, `64/64` préfixe identique). `BOTH_WARM wall` : `K=2` **`68,6 → 58,2 ms`**, `K=3` **`78,7 → 65,9 ms`**, `K=4` **`81,7 → 77,0 ms`**.
- **Test A/B `ATHENA_STRIPE_MIN`** (`8192` 2-rail vs `65536` 1-rail) : 2 rails légèrement meilleurs (`29,53` vs `28,98 tok/s` greedy) → défaut `8192` conservé.
- **DSpark `k_cap`** réduit de `256 → max(64, top_k)` (4× moins d'octets USB4 par position de draft).
- **`--cache-gb 108 --preload-gb 106` + `ATHENA_MIN_FREE_GB=3.5` testé puis revenu à `--cache-gb 106 --preload-gb 104` + `ATHENA_MIN_FREE_GB=5.5`** : `108/3.5` ne laissait que ~900 Mo de RAM `free` sous les lectures buffered Engram (déclenchant des stalls `kswapd` de 20–60 ms sur `t_draft`) ; à `106/104` + `MIN_FREE=5.5` (`6 016` experts/rang, `MemAvailable` `5,7 / 6,0 Go`), `t_draft` reste stable à `~7,9 ms`, `t_ver[2] = 72,7 ms`, `rereads = 0`.
- **`ATHENA_DSPARK_PCUM=0.08`** conservé (laisse `SpecPilot` évaluer `K=3..6` plus librement tout en restant 100 % lossless).

#### 3.5.8 Optimisation DSpark (`dspark.py`, `batch.py`, `verify.py`, `model.py` — 100 % lossless)
- Attention PM4 fusionnée en 1 graphe `gr_attn` sur les 3 couches DSpark (`k_rope_multi` + `k_copy_slot_batch` remplaçant 30 launches Python), `_noise_h0` précalculé et `self.idxs` mis en cache (`init` : `0,54 → 0,09 ms`).
- Fusion `k_head_i4_t5` + `k_mk_i4_add(0)` dans une seule soumission GPU (garde `logits[0]` dans le cache MALL 32 Mo) + `delta_q=6.5` + `x_conf_dots` batché (`head+mk` : `3,11 → 2,25 ms`).
- `feed_main_k(..., sync=False)` asynchrone recouvert par `vf.commit()` contigu (`feed` : `0,73 → 0,27 ms`, `commit_rew` : `0,19 → 0,14 ms`) + `m.gpu.finish()` avant copie CPU dans `DS41KVSlot.copy_from_active()`.
- Total DSpark (`draft + feed + commit`) : **`10,38 ms → 8,50 ms`** (`−1,88 ms/step`, `−18,1 %`), **100 % bit-exact** (`191/192` Top-1, `64/64` préfixe identique prose FR & code Python).

#### 3.5.9 DSpark v2 & VerifyRunner Multi-Expert (`head_asm.py`, `dspark.py`, `verify.py`, `batch.py`, `model.py` — 100 % lossless, commits `58445ad`..`907ab5e`)
- **`k_head_i4_t5` saturé (`head_asm.py`)** : diagnostic `noarith` (`747 µs`, `222 GB/s`) prouvant que `k_head_i4_t5` (`1 074 µs`, `154 GB/s`) était borné par les 200 `gload(128)` L0 de `xv` et 896 VALU/step → réécriture `v_dot2_f32_f16` + LUT 1 Ko LDS `f16x2` + staging LDS 2,5 Ko partagé entre les 4 waves + double-buffering poids (`95 VGPRs` ≤ 96) → **`1 074 µs → 765 µs`** (`216,7 GB/s`, à **2,4 %** de la borne `loads-only`).
- **`k_top_filter_batch` & `k_argmax_batch` vectorisés `4× gload(128)` (`head_asm.py`)** : `112 µs → 30–50 µs` et `91 µs → 49 µs` (100 % bit-exact, accélère à la fois DSpark et `verify_sample_speculative`).
- **PM4 graphs `feed_main_k(K=1..6)` + `exchange_raw` `f32/i32` (`k_cap=64`, `512 B` vs `4 096 B` `exchange_bytes`) + coupe précoce `SpecPilot` en lockstep dans `draft()`** : `0,0 %` de drafts gaspillés (`321/321`), `mk` `1,10 → 0,54 ms`, `feed` `0,27 → 0,10 ms` (`sync=False`), **`t_draft` `7,95 → 5,31 ms`**.
- **`SpecPilot v2` `q_tok`-aware (5 buckets `<0,22 / 0,42 / 0,65 / 0,85`)** : à `T>0`, `eff_conf = sqrt(conf * q_tok)` sépare les tirages de queue (`q_tok < 0,15` : `17–23 %` acc → coupés avant `verify`, `−40 %` de misses SSD inutiles sur `T=1.0` warm) des tirages confiants (`q_tok ≥ 0,70` : `84–93 %` acc) et débloque les chaînes profondes `K=5, 6` (`4,48–5,29 tok/step`). A/B `ATHENA_DSPARK_HEAD=i6` vs `i4` : `i6` gagne ~1 % d'acceptation mais coûte `+0,9 ms/step` → `i4` conservé par défaut (`i6` opt-in).
- **Multi-expert `k_p8_5120_t{2..4}_me` / `k_p8_2304_t{2..4}_me` + compresseur batché `k_bf16_gemv_t{K}` dans `verify.py` & `dspark.py`** : remplace 18–36 lancements/couche par 1 dispatch/taille (`moe` `7,9 → 6,0 ms`, `attn` `1,55 → 1,0 ms`, `comp_idx` `1,45 → 0,90 ms` à `K=6`) + correctif `fused_attn=False` pour le batching concurrent `B ≥ 2` dans `batch.py`.
- **Résultats unprofiled (100 % lossless, `191/192` TF Top-1)** :
  - Python Dijkstra chaud (`T=0.0`, 117 tok) : **`39,42 → 47,13 tok/s`** (`2,48 s`, reproductible `47,13 / 47,11`).
  - Suite 3 domaines (`fr_prose` + `py_code` + `physics`) : chaud `T=0.0` **`32,06 tok/s`** (`t_draft = 5,40 ms`), froid `T=1.0` **`20,18 tok/s`**, `B=2` concurrent validé.
  - Note `tbrelay` : `/dev/tbstream{0,1}` sont `root:root 0600` (`NO_SUDO`), et le profil `verify` a montré que `net` (80 all-reduces USB4) ne coûte que `11,1–13,4 ms/step` (`~139–167 µs`/AR). Note tree drafting 2 branches : rejeté par le modèle de coût MoE (`+12,7 ms`/ligne exige `p(top-2) > 0,39`).

#### 3.5.10 Fastpaths C (`athena_fast.c`) + GPU Engram Gate + Exact 6-bit Greedy Head (commits `55 tok/s` push — 100 % lossless)
- **`athena_fast.c` (`build/libathena_fast.so`, `gcc -O3 -march=native`)** :
  - `c_exchange_raw` : échange full-duplex 1 ou 2 rails **sans GIL et sans exceptions Python `BlockingIOError`** avec polling entrelacé des 2 câbles USB4 (`athena_dist.py`).
  - `c_verify_moe_fast` : assignation balancée + packing pointeurs `me_*`/`p8_*` + émission directe des paquets PM4 KFD dans le ring buffer pour tous les experts chauds (`~1,5 µs/couche`, `0,06 ms` sur 40 couches vs `6,0 ms` Python — **100 % caché derrière `gr3_sh`**, fallback Python transparent dès qu'un expert est froid ou non touché).
  - `c_dspark_route_and_moe` : routage `sqrt(softplus)` top-3 + packing + émission PM4 directe des 3 couches DSpark (`t_draft` : **`5,40 → 4,92–5,32 ms`**).
  - `c_engram_deq_f32` & `c_engram_unpack_bf16_pair` + **`k_engram_gate_batch` sur GPU** + `exchange_raw` (zéro lecture/écriture CPU de `h0` depuis GTT) + tranches ring zéro-allocation `w_ixs`.
- **Head glouton exact 6-bit Cauchy-Schwarz (`gr_head_greedy` dans `verify.py`)** : pour `full_logits=False`, `k_head_i6_s1_t{K} + k_head_thr(delta=0) + k_head_i6_s2 + k_argmax_batch` fusionné dans un seul graphe PM4 (`2,82–3,09 ms → 1,29–1,62 ms`, `−1,50 ms/step`, 100 % bit-exact).
- **Résultats unprofiled (100 % bit-exact `191/192` TF Top-1, `64/64` exact prefix)** :
  - Latences `verify` chaudes : **`t_ver[2..6] = 53,8 / 62,0 / 69,4 / 82,5 / 87,5 ms`** (vs `72,7 / 87,3 / 99,5 / 113,0 / 126,4 ms` avant → **`−19 à −39 ms/step`**, `1,35×–1,44×` plus rapide).
  - Python Dijkstra chaud (`T=0.0`, 117 tok) : **`54,97 tok/s` wall (`2,129 s`)** (`K=6` : `5,87 tok/step` → **`63,2 tok/s` sur les steps `K=6`**), reproductible `54,84 / 54,97 tok/s`.
  - Suite 3 domaines `T=1.0` : froid **`20,90 tok/s`** (`t_draft = 4,92 ms`), chaud **`25,98 tok/s`** (même avec 464 misses) ; `eval_top1_local.py` free-run **`32,02 tok/s`** moy. (`py_code` **`39,61 tok/s`** avec misses).

#### 3.5.11 Transport direct `--transport tbstream` (`/dev/tbstream{0,1}` sans `tbrelay`) & audit du plafond matériel (100 % lossless)
- **Accès direct `/dev/tbstream{0,1}` (`athena_fast.c`, `athena_dist.py`, `server.py`, `model.py`, `tests/test_dist.py`)** :
  - `c_tbstream_exchange` (chunking lockstep `128 KiB/rail` pour ne jamais saturer le ring RX 1 MiB sur les all-reduces de préfill), `_RawCharFD` (lecture/écriture zéro-copie via `np.frombuffer` supportant les `memoryview` read-only Engram), `TBSTREAM_STRIPE_MIN=256`, `busy_poll=1`, `throttling=0`, `root:<user> 0660`, persisté dans `/usr/local/sbin/usb4stream-rails.sh` sur `leader` et `peer` (backup `.bak` conservé, `tbrelay` désactivé).
  - Microbench `tests/test_dist.py --transport tbstream` : `10 KB BF16` **`29 µs`**, `20 KB F32` **`30 µs`**, `256 KB` **`179 µs`** (`1,46 GB/s`/dir), `4 MB` **`1,995 ms`** (`2,10 GB/s`/dir = `4,20 GB/s` full-duplex), **`0 %` CPU idle** sur les deux nœuds (`vmstat`).
- **Résultats unprofiled (100 % bit-exact `191/192` TF Top-1, `64/64` exact prefix)** :
  - Latences `verify` chaudes : **`t_ver[2..6] = 53,2 / 59,6 / 67,8 / 80,8 / 85,8 ms`** ; `t_draft = 4,72–5,20 ms`.
  - Python Dijkstra chaud (`T=0.0`, 117 tok) : **`55,92 tok/s` wall (`2,092 s`)** (`55,72–55,92 tok/s` reproductible, 0 miss).
  - Suite 3 domaines `bench_ds_ab.py` (`T=1.0`) : froid **`21,08 tok/s`** (`t_draft = 4,77 ms`), chaud **`27,03 tok/s`** (`t_draft = 4,72 ms`, vs `25,98` sous `usb4`) ; `T=0.0` : froid **`17,58`**, chaud **`29,69 tok/s`** ; `eval_top1_local.py` free-run **`33,45 tok/s`** moy. (`py_code` **`41,62 tok/s`**).
- **Profil exact `verify(K=6)` (`83–85 ms`) & test réfutant sur la réplication d'experts chauds** :
  - Décomposition mesurée à 0 miss : `gpu_ar2` (MoE + shared FFN) **`46,5 ms`** vs **`46,0 ms` de plafond théorique LPDDR5X (`208,5 / 212 GB/s`, 98,3 % de saturation matérielle !)** ; `gpu_ar1` (40 couches attention) **`19,4 ms`** (`151 GB/s` effectif) ; `ffn_sh` (`gr3_gate`) **`3,1 ms`** ; `net_ar1` **`2,2–2,7 ms`** ; `net_ar2` **`6,4–7,4 ms`** (`1,1 ms` filaire + asymétrie MoE strict-owner) ; `engram` **`1,9–2,3 ms`** ; `head` **`1,5–1,8 ms`**.
  - Test réfutant `ATHENA_REPLICA_TOP_K=12` (réplication top-12/couche = 4,2 GiB/rang pour équilibrer `net_ar2`) : **rejeté** — fait tomber la parité Top-1 (`191/192 → 188/192`, changement d'ordre de réduction BF16 entre rangs) et augmente les misses de `+21 % à +122 %` sur les 3 domaines (`T=1.0` chaud `27,03 → 24,33 tok/s`, `eval_top1` `33,45 → 28,80 tok/s`). La partition stricte disjointe (`100 %` des `208 GiB` dédiés à des experts uniques) reste strictement optimale.

#### 3.5.12 Scaling multi-slots (`B = 1..64`), Leviathan Batched DSpark `T > 0`, Anti-Thrash 2-Hit Ghost, Prefill Packé & Fastpaths C (100 % lossless)
- **Optimisations déployées (`athena_fast.c`, `athena_serve.py`, `server.py`, `models/deepseek_v41/{model,batch,dspark}.py`)** :
  - **2-Hit Ghost Anti-Thrash (`_cold_seen` + `_get_pf_tmp_slots(32)` dans `model.py`)** : les experts froids de faible multiplicité (`cnt <= 1..3` selon `N`) passent en streaming par le ring scratch 32 slots à la 1re vue et ne sont promus dans `exp_cache` qu'à la 2e vue — supprime le thrashing Belady (`97 %` de rereads à `B = 64` mixte) et protège le cache chaud single-slot (`B = 1 T = 1.0` post-`B=64` : **`16,9 → 38,0 tok/s`**, TTFT `4×` plus rapide).
  - **Hit-First Split-Launch MoE + `c_medium_moe_prep` / `c_medium_moe_pack_wave` (`athena_fast.c`, `batch.py`)** + invalidation `GL2/GLK` (`self.gpu._open = False` dans `_fetch_experts_wait`) : recouvre les lectures NVMe derrière le calcul GPU des experts hits sur `B = 7..64`, Batched DSpark et `continue_native_prefill` (`B = 1`), et remplace les 20 listes Python de packing par du C.
  - **Batched DSpark étendu** : glouton `T = 0.0` jusqu'à **`B = 32` (`dk = 1`, 64 lignes)** et **stochastique `T > 0` lossless Leviathan `p/q` (`B = 2..8`)** + `c_verify_moe_fast` / `gr_head_greedy` / GPU Engram dans `step_batch(B=2..6)` + sampling distribué batché `sample_tokens_batch` (1 seul `exchange_raw`) + compresseurs `ratio = 1` & `ratio = 2` batchés.
  - **Prefill multi-requêtes packé (`CMD_SRV_PREFILL_PACK` dans `athena_serve.py`, `batch.py`, `model.py`)** : packe les requêtes en attente en micro-batches de 64 tokens (`B = 64` prefill `22,25 s → 13,77–14,21 s`, **`−36 %`**, `agg_wall` **`51,8 → 63,1 tok/s`** ; `B = 32` `11,77 s → 7,11–7,26 s`, **`−39 %`**, `agg_wall` **`43,0 → 57,2 tok/s`**).
- **Matrice `B = 1, 2, 4, 8, 12, 32, 64` (100 % lossless, `191/192` TF Top-1 à froid, `B = 1` Dijkstra chaud `55,52–55,79 tok/s`)** :
  - `code` `T = 0.0` (DSpark vs No-DSpark, `agg_dec` tok/s) : `B=1` **33,5** vs 16,3 (`2,06×`) | `B=2` **36,4** vs 24,6 | `B=4` **35,3** vs 24,1 | `B=8` **39,6** vs 35,2 | `B=12` **63,0** vs 41,9 (`1,50×`) | `B=32` **83,2–94,2** vs 67,5 | `B=64` **110–117,6** vs 93,9 (`63,1 tok/s` wall).
  - `code` `T = 1.0` (DSpark Leviathan vs No-DSpark) : `B=1` **38,0** vs 21,9 (`1,74×`) | `B=4` **37,8–42,1** vs 26,8 (`1,57×`) | `B=8` **50,7** vs 35,4 (`1,43×`) | `B=32` **76,6** vs 74,3 | `B=64` **84,1** vs 74,6 (`53,9 tok/s` wall).
  - `french` `T = 0.0 / 1.0` (DSpark) : `B=32` **76,0 / 79,6 tok/s**, `B=64` **108,7 / 112,7 tok/s** (`114,5` No-DSpark `T=1.0`).
  - `math` `T = 0.0 / 1.0` (DSpark) : `B=32` **77,9 / 77,7 tok/s**, `B=64` **94,5 / 90,8 tok/s** (`102,3` No-DSpark `T=1.0`).
  - `mixed` (8 domaines distincts en parallèle, `B=32/64`) : **48,2 / 44,8 tok/s** (`T=0.0`) et **40,0 / 42,6 tok/s** (`T=1.0`) — illustrant directement la croissance du working set MoE inter-domaines (5 100–6 050 misses NVMe à `B = 64` mixte vs ~1 050–1 400 sur domaine homogène).
  - Profil `MD_PROF(N=34, 0 miss)` : `gpu_ar2 = 146,4 ms` pour 1 624 experts (`30,5 GB / 208,5 GB/s = 98,3 %` LPDDR5X) → plafond matériel réel sur 32 conversations distinctes = ~120–142 tok/s sans DSpark (~180–220 tok/s avec DSpark chaud à 0 miss).

#### 3.5.13 Prefill Passes 3–4 (100 % lossless) : `k_wmma_mqa_bf16_32h`, FP8 128×128, split MoE mesuré & fix kernarg-slab `athena_kfd.py`
- **Microbenchmark isolé KFD sur gfx1151 (`leader` & `peer`)** :
  - **Attention MQA 2-KV (`M=1024, nh=64`)** : nouveau kernel 32 têtes/WG pré-déquantifié BF16 `k_wmma_mqa_bf16_32h` + `k_f32_to_bf16_rn` + `k_deq_fp4_512_bf16` (`wmma_asm.py`, 176 kernels HSACO, 0 scratch) — **`max_abs_diff = 0.000e+00` (`bit_identical=True`)**, **`9,43 → 5,76 ms/L` (`1,64×`)** sur DSA et **`4,57 → 1,60 ms/L` (`2,85×`)** sur L0/L1 SWA (`win=128`).
  - **GEMM FP8 dense (`M=1024`)** : `k_wmma_fp8_gemm` (128×128) atteint **28,4–28,7 TFLOP/s** (`wq_b 4,83 → 3,63 ms`, `wo_b 5,62 → 5,11 ms`) et `k_wmma_fp8_v2_grp4` reste **9–36 %** plus rapide que `v3_grp4` sur `wo_a` (`2,68 ms` à `M=1024, og=8`).
  - **MoE MXFP4 (`64` experts, `cnt=5..128`)** : dispatch optimal mesuré `cnt=5..16 → v3_me`, `cnt=17..64 → v2_me`, `cnt>=65 → v2`.
  - **Multi-slot Packed Decoder (`prefill.py`)** : `batch_runner._ensure_medium()` avant `md_logits`, cache `dec_idxs_cache` pour `n_dec_ub > 1` (supprime ~40 000 itérations Python sur `C8/C16/C32`), garde monotone `_comp_bf_key`, recouvrement `gate_w` via `fence_g` (buffer `e_ha_bf` dédié pour `sh_w2`), et **fix critique `athena_kfd.py` (`self._fence_put`)** empêchant `g.wait(fence_g)` de réinitialiser `self._koff = 0` ou `submit()` de sauter un `RELEASE_MEM` après un `g._kick()` asynchrone.
- **Scores propres (zéro flag de profilage, `--cache-gb 100 --preload-gb 98`, `190/192` TF Top-1 à froid, 0 hang)** :
  - **Prefill single-slot (`C1`)** : `C1×264` **`237–257 tok/s`** (`1 026–1 116 ms`), `C1×596` **`527 tok/s`** (`1 131 ms`), `C1×1177` **`782 tok/s`** (`1 505 ms`), **`C1×2007 = 934,8 tok/s` (`2 147 ms`, +77 % vs 527 tok/s baseline)** (`938,3 tok/s` avec 48 misses sous `DPM=high`).
  - **Prefill multi-slot packé (`C4..C32`)** : **`C4×517 = 899,1–904,6 tok/s`** (`2 286–2 300 ms`, **+158 %** vs ~350), **`C8×268 = 783,1 tok/s`** (`2 738 ms`, **+213 %**), **`C16×102 = 539,1 tok/s`** (`3 027 ms`), **`C32×64 = 547,4–600,2 tok/s`** (`3 412–3 741 ms`, **+528–567 %** vs ~90).
  - **Decode (`B=1..64`)** : `B=64` glouton **`101,1 tok/s`** (`90,5 tok/s` e2e), `B=32` **`68,3 tok/s`**, `B=12` **`44,2 tok/s`**, `B=8` **`30,4 / 32,0 tok/s`** (`T=0.0 / 1.0`), `B=4` **`20,1 / 24,2 tok/s`** (`T=0.0 / 1.0`), `B=1` warm `27,8–44,2 tok/s` (selon prompt & misses) ; vérifié en prod `--cache-gb 106` : `t_ver[2..6] = 55,7 / 61,7 / 68,9 / 78,7 / 86,2 ms` (0 miss), `B=1` Dijkstra `51,52 tok/s` (`T=0.0`) et `43,40 tok/s` (`T=1.0`).
  - **Batched DSpark `M = 192` (`B = 2..64` glouton `dk = 5` jusqu'à `B = 32` / `dk = 2` à `B = 64`, `B = 2..16` sampling `T > 0`)** : `athena_fast.c` (`slot_w[2048]`, chunking 64 lignes dans `c_medium_moe_pack_wave`, `N <= 320` dans `c_dspark_batch_moe`), `batch.py` (`M = 192`, grilles `gy64`/`gy128`, `md_head_ap` réduit à 16 lignes, alias `md_eha = md_eh1`), `dspark.py` (`MAX_B = 64`, `b_logits` 192 lignes), `model.py` (`s_am_*` 256), `prefill.py` (fix identité `is not old` dans `_base_bufs`). Premier run mesuré à `B = 32 R1` (349 misses froids) : **`140,3 tok/s` e2e (`163,8 tok/s` decode)** avant blocage réseau de `peer`.

---

## 4. Papiers DeepSeek-V4 / V4.1 / CED / Engram / DSpark

### 4.1 « DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression » — arXiv:2609.19969 (17 sept. 2026)

Rapport technique **exact de notre modèle** :
- 552 B de backbone + 196 B de paramètres Engram ; contexte 1 M tokens ; multimodal (DeepSeek-ViT).
- **CED (Causal Encoder-Decoder)** : 40 couches = 20 encodeur + 20 décodeur. Pour `l > L/2`, le KV global est projeté depuis `H_{L/2}` :
  `C_l = H_{L/2} W_l^{KV}`, `Z_l = H_{L/2} W_l^Z`.
  → prefill : 8 B actifs/token ; decode : 16 B actifs/token ; complexité prefill `O(NL) → O(NL/2 + n_win·L/2)`.
- **SWA Bounded Replay** : ne rejoue que les `n_win=128` derniers tokens du prompt pour reconstruire le SWA KV, au lieu de `L × n_win`. C'est **approximatif** (SWA tronqué au début du replay), qualité jugée équivalente par DeepSeek. Réduit le KV persistant à ~1/8 de V4-Flash.
- **CSA2 (Compressed Sparse Attention 2)** : trois modes statiques par couche :
  - **Full** : calcule main KV, projette l'indexer K, calcule ses Top-K indices ;
  - **Reindex** : réutilise main KV + indexer K du dernier Full, recalcule ses propres Top-K avec sa query d'indexer ;
  - **Reuse** : réutilise main KV et Top-K indices sans recalculer l'indexer ;
  - chaque couche garde sa query globale et son SWA KV.
- **Hierarchical Sparse Indexer** : la première couche Full du décodeur construit un pool de blocs candidats à partir de ses Top-512 ; les couches Reindex suivantes ne scorrent que dans ce pool borné.
- **FP4 main KV** : MXFP4 `E2M1` + une échelle `E4M3` par 16 canaux, quantifié après RoPE, QAT ; SWA KV reste en FP8. KV global : **890 octets/token** (~1/4 de V4-Flash, 437× moins que V1).
- **Single-Pass mHC** : le mixage d'entrée utilise les coefficients du bloc précédent, permettant un kernel fusionné et divisant par 2 le trafic mémoire des activations.
- **Engram** : 196 B répartis en 2 modules aux couches **1 et 14** ; ordres `{2,3,4}`, 8 têtes de hachage, dimension d'embedding 2048 par ordre, ~16 M entrées par tête (nombres premiers distincts), tables et projections K/V en FP8. Adressage déterministe → **prefetch depuis la mémoire hôte via RDMA en arrière-plan**, celui du premier module recouvrant le calcul du premier bloc Transformer.
- **DSpark** : 3 blocs Transformer, fenêtre glissante 128 ; 5 positions de draft en parallèle + Markov head bas-rang + confidence head par position ; scheduler basé sur la survie du préfixe et les courbes de débit moteur.
- Fusions : une couche CSA2 Reuse s'exécute en **15 kernels en prefill et 11 en decode**.

### 4.2 « DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence » — arXiv:2606.19348 (26 avr. 2026)

- Preview V4 : Pro 1,6 T (49 B actifs) / Flash 284 B (13 B actifs), 1 M de contexte.
- Architecture hybride **CSA + HCA**, **mHC**, optimiseur **Muon**.
- À 1 M tokens : **27 % des FLOPs** et **10 % du KV cache** de DeepSeek-V3.2.
- V4.1-Flash est un successeur architectural (40 couches, 384 experts, Nouveau CED/CSA2/Engram/DSpark).

### 4.3 « Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models » — arXiv:2601.07372 (Engram)

- Mémoire conditionnelle par lookup n-gram en `O(1)` : compression du tokenizer, hachage multi-têtes, gating contextuel, intégration multi-branches.
- Loi d'allocation en U : **~20–25 %** des paramètres sparse alloués à l'Engram, 75–80 % au MoE.
- Engram-27B vs MoE-27B iso-paramètres/iso-FLOPs : MMLU **+3,4**, CMMLU **+4,0**, BBH **+5,0**, ARC-C **+3,7**, HumanEval **+3,0**, MATH **+2,4** ; Multi-Query NIAH **84,2 → 97,0**.
- Déport d'une table de 100 B de paramètres en RAM hôte (H800, backbone dense 8 B) : **6315 → 6140 tok/s**, soit **−2,8 %**.
- Piste de stockage hiérarchique selon la distribution de Zipf des n-grams : lignes chaudes en HBM/DRAM, froides sur SSD.
- Adressage déterministe : le prefetch des lignes peut être lancé tôt depuis le CPU/hôte.

### 4.4 « DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation » — arXiv:2607.05147 (6 juil. 2026)

- Drafteur : 3 blocs Transformer, fenêtre 128 ; backbone parallèle pour 5 positions + **Markov head** bas-rang (dépendances intra-bloc) + **confidence head** (probabilité d'acceptation conditionnelle par position).
- Scheduler : combine survie du préfixe et courbes de débit profilées pour choisir la longueur de vérification `K`.
- Longueur acceptée vs EAGLE-3 : **+30,9 % / +26,7 % / +30,0 %** (Qwen3-4B/8B/14B) ; vs DFlash : **+16,3 % / +18,4 % / +18,3 %** ; gains aussi sur Gemma4-12B.
- Production DeepSeek-V4 : V4-Flash **+60–85 %** de vitesse par utilisateur vs MTP-1 ; V4-Pro **+57–78 %**.
- Code : `deepseek-ai/DeepSpec`.

---

## 5. Littérature générale : prédiction des experts et routage

### 5.1 « How Predictable Is Expert Routing in MoE Models? » — arXiv:2612.13265 (8 déc. 2026)

**Question :** quelle part du routage futur est déjà fixée par le passé ?
- Décodage sampling (`temperature=0.8`, `top_p=0.95`), fork en 8 branches au même état ; 16 modèles MoE chat (6,9 B–355 B), + DeepSeek-V3-Base et R1-Zero (671 B) ; ~14 000 forks et ~113 000 branches sur 5 checkpoints.
- Décomposition de variance :
  - `σ_b²` = variance entre moyennes des forks (fixée par le passé) ;
  - `σ_w²` = variance intra-fork (décidée par le sampling futur) ;
  - plafond `ρ(N) = σ_b²/(σ_b²+σ_w²)` ; captured share `κ = 1 − E‖q−q̂‖²/σ_b²` ; `R² = ρ·κ`.
- Résultats :
  - `N=1` : médiane `ρ(1) ≈ 0,90` (0,86–0,95) ; `N=64` : médiane `ρ(64) ≈ 0,18` (0,12–0,33) ; mémoire de routage `τ = 6,9–15,5` pas.
  - DeepSeek-V2-Lite : 0,86 / 0,12 / τ=7,4 ; DeepSeek-V3-Base : 0,77 / 0,12 / τ=4,4 ; DeepSeek-R1-Zero : 0,87 / 0,09 / τ=8,6 ; Qwen3-30B-Instruct : 0,94 / 0,33 / τ=13,6.
  - **Router lens** : appliquer le routeur `L+1` au hidden state entrant de `L` récupère **~83 %** des experts de la couche L+1 (77–89 % sur 6 modèles supplémentaires).
  - Meilleur prédicteur entraîné : `κ = 0,55` à `N=1`, 0,39 à `N=2`, 0,26 à `N=4`, 0,35 à `N=16` (linéaire) ; recall ~**70 %** à `N=1` vs ~**95 %** pour un prédicteur parfait.
  - Augmenter données/capacité ne gagne pas >0,02 de κ ; l'information manquante est le **token futur non encore échantillonné** (à `N=16`, donner le vrai token cible fait passer le recall de 40 % à 56 %).
  - Contribution des signaux à `N=1` : distribution du prochain token 0,03–0,10 de κ (~6 pts de recall), hidden states ≤0,05, attention <0,005 ; à `N=16`, aucun signal ne bouge κ de plus de ~0,02.
  - **Récurrence des experts** : ~7× plus de chances qu'au hasard de revenir au pas suivant, encore 3,9× à 64 pas.
  - **Fenêtre de 64 tokens** : plafond **0,89–0,96**, presque le plafond `N=1` ; ensemble de travail plus étroit (ex. Qwen3-Next-80B ~1/4 des experts/couche, DeepSeek-V2-Lite presque tous).
  - **Cache** : Belady = 52 % de bytes en moins que LRU à cache 4k/layer batch 1 ; éviction guidée par prédiction économise **12–14 %** de temps de décodage simulé à 25 GB/s (batch 1), 11–15 % par modèle, jusqu'à 20 % (Moonlight) avec prédiction fenêtre 16 pas ; à 200 GB/s seulement 2–5 % ; à batch 8, 1,6–2,3 % (next-step) / 0,7–1,4 % (16-step).
  - Le classement près de la frontière du cache compte plus que κ global ; 66 comparaisons où κ augmentait n'ont donné moins de bytes déplacés que dans 28 cas.
  - Post-training rallonge la mémoire de routage dans les 6 familles testées ; un prédicteur transfère entre étapes post-training mais pas base↔SFT.
- Code/données : `github.com/DaizeDong/moe-routing-predictability`, prédicteurs Hugging Face `DaizeDong/moe-routing-predictors`.

### 5.2 Méthodes de prédiction `n+1` (couche suivante)

- **FATE** (arXiv:2502.12224) :
  - similarité cosinus moyenne des entrées de gate adjacentes ~88,8 % (`Gate_in_i` vs `Gate_in_{i+1}`), 93,05 % avec `Attn_in_{i+1}`, 83,84 % avec `Attn_in_i` ;
  - précision top-k ~78,8 % en décodage sans entraînement ; préchargement des experts au-dessus du 75e percentile de confiance : **97,15 %** de précision ;
  - jusqu'à **4,1×** decode / **4,5×** prefill vs load-on-demand (Qwen1.5-MoE) ;
  - cache *shallow-favoring* (couches 0–3 entièrement cachées) + ARC ; jusqu'à 99,08 % de hit.
- **MoE-CORE** (arXiv:2610.01950) :
  - prédiction `r̂_{l+1,t}=R_{l+1}(h_{l,t})` ; budget `n_hide = floor((T_overlap − τ_launch)β / s_expert)` ;
  - cache **RHAC** : fréquence récente + EMA + score gate courant − âge ;
  - allocation de capacité **non uniforme par couche** ;
  - DeepSeek-V4-Flash (40 couches MoE, 256 experts, top-6) : TPOT 38,0–44,8 ms vs 1268,9 ms pour vLLM Prefetch ; 1,15–1,75× vs load-on-demand ; avec MTP depth 2 + substitution : 21,5 ms TPOT ; l'option substitution est approximative, pas la voie principale exacte.
- **SpecPrefetch** (arXiv:2607.24787) :
  - adaptateur low-rank par paire de couches `ẑ^{l+1} = B_l A_l x_l`, distillé par KL depuis le routeur gelé ;
  - 6,48 M paramètres pour Qwen3-VL-30B (0,5× un MLP unique, 3,1 % ProMoE) ;
  - ExpertRecall@8 ~85–89 %, @10 ~92–95 %, +4–6 pts vs FATE ;
  - budget de prefetch `M_max` piloté par la fenêtre calcul/I/O ; pic de débit à `M_max=8`, au-delà ça dégrade ;
  - routeur natif conservé → lossless ; surcoût prédiction/contrôle −0,5 % ;
  - l'abstract v2 mentionne aussi un adaptateur léger partagé et un code `github.com/wei390/SpecPrefetch`.
- **Speculating Experts** (arXiv:2603.19289) :
  - état quasi-caché `q_l = LN_{l+1}(r_l + Σ_{e∈S_l} g_{l,e} d_{l,e})` avec `d_{l,e}` contribution moyenne hors-ligne de l'expert ;
  - rappel ~90 % au-delà des premières couches sur Qwen3-30B ; estimateur entraîné 17 M params / 4 M tokens pour les premières couches ;
  - réductions TPOT 9–14 % (A6000), 5–8 % (A100/GH200) ;
  - exécuter les experts prédits modifie le routage → **lossy** ; chez nous, prédiction uniquement pour préchargement/cache.
- **ProMoE** (arXiv:2410.22134) :
  - MLP 2 couches/layer ~2 M params, CPU ~200 µs, précision moyenne **84,7 %** (vs 58,3 % token-based, 66,9 % skip/gate sur Qwen/DeepSeek) ;
  - *stride prefetching* : prédire une couche plus loin pour cacher les 200 µs, coût ~5 % de précision ;
  - 2,20× prefill (max 3,21×), 2,07× decode (max 5,02×) ;
  - `GoodPred` metric, chunked prefetching, early preemption, reordered inference.
- **Pre-Attention Expert Prediction** (arXiv:2511.10676) :
  - prédit la même couche **avant le bloc d'attention** avec 2 fonctions linéaires et une perte ranking-aware ; gère aussi la première couche ;
  - précision 93,03 % DeepSeek-V2-Lite, 94,69 % Qwen3-30B, 97,62 % Phi-mini-MoE (+15 pts absolus vs SOTA).
- **CommitMoE** (AAAI 2026) :
  - MLP léger prédisant la couche suivante ; extension cross-token (dernière couche MoE du token `t` → première couche MoE du token `t+1`) ;
  - exécution spéculative des experts prédits = approximative, mais l'architecture du prédicteur est réutilisable pour le préchargement.
- **PPLG** (ScienceDirect 2025) :
  - gate lookahead prédisant les experts des `n` couches suivantes, *layer-wise gate alignment* pour aligner les experts entre couches, *speculative expert scheduling* ;
  - jusqu'à +62 % de débit vs Mixtral-offloading (avec quantification 2–4 bits → lossy).
- **ExpertFlow** (arXiv:2410.17954 / 2510.26730) :
  - prédicteur Transformer T5 encoder-decoder prédisant toutes les couches en une passe ; jusqu'à 95 % de précision, cache hit 91,96 %, jusqu'à 10× de débit vs baselines ;
  - version 2510.26730 : profondeur adaptative par token, prédicteur entraîné +21,8 % (max +30,4 %) vs pre-gate ; pre-gate DeepSeek 26,4 % vs 63,4 % sur leur métrique.
- **LayerScope / PreScope / LLaPor** (arXiv:2509.23638, ICS 2026) :
  - prédicteur layer-aware : architecture différente selon groupes de couches (entrée/sortie vs intermédiaire), PCA des hidden states ;
  - 0,5–2,8 Mo par prédicteur, latence 0,12–0,48 ms/couche ;
  - Top-2 100 %, Top-3 97–100 %, Top-4 94–99 % (DeepSeek 94 %) ; généralisation DPO/LLaVA ~4–5 % de baisse ; +15–68 % vs FATE ;
  - PreSched : coût global préfetch vs on-demand, AsyncIO ; ablation : retirer LLaPor coûte ~20 % de débit.
- **OD-MoE** (arXiv:2512.03927) :
  - prédicteur « shadow model » quantifié qui tourne en avance (SEP) : 99,94 % de recall en FP16, 97,34 % INT8, 95,67 % NF4 ;
  - cacheless, chargement juste-à-temps sur nœuds edge distribués ; ~75 % de la vitesse full-GPU avec 1/3 de la mémoire ; très coûteux en pratique (modèle shadow).
- **MoE-Beyond** (arXiv:2508.17137) :
  - prédicteur Transformer léger en multi-label sequence prediction sur **66 M** de traces d'activations (DeepSeek-V2-Chat-Lite, LDJnr-Puffin) ;
  - WebGLM-QA : **97,5 % accuracy**, **86,6 % F1** ; cache hit GPU **17 % → 72 %** quand seuls 10 % des experts tiennent en cache.
- **ST-MoE** (arXiv:2606.15453) :
  - prédicteur sans entraînement : **CCT** (table de co-activation expert `e` couche `L` → top-k experts couche `L+1`, compteurs de confiance 2 bits mis à jour en ligne) + **HT** (top-k réels de la couche visée au token précédent) ;
  - 85 % de précision annoncée (Qwen/DeepSeek), speedups simulés 2,5×/2,2×/1,5× vs GPU/Adap-Gating/Pre-gated MoE ;
  - notre test sur trace : ~40 % à budget égal, ~58–59 % avec 1,8× de sur-prédiction (voir §3.2.4).
- **Patterns behind Chaos: Forecasting Data Movement for Efficient Large-Scale MoE LLM Inference** (arXiv:2510.05497, ISCA 2026) :
  - profiling 4 grands MoE (200–1000 B), 24 000 requêtes, >150 GB de traces (dataset public) ;
  - six insights temporels/spatiaux ; corrélations inter-couches et inter-tokens fortes ;
  - patterns prefill/décode cohérents (Spearman ≥ 0,7) ;
  - placement d'experts prefill-aware : jusqu'à 1,25× sur le calcul MoE ; wafer-scale 6,6× via modifications architecturales.
- **Not All Models Suit Expert Offloading: On Local Routing Consistency of MoE Models** (arXiv:2505.16056) :
  - métriques SRP (Segment Routing Best Performance) et SCH (Segment Cache Best Hit Rate) ;
  - 20 MoE LLMs : compromis fort entre cohérence locale et équilibre de charge local ; l'équilibre global peut coexister avec une bonne cohérence locale ;
  - les shared experts réduisent la cohérence locale ; les experts spécialisés par domaine contribuent plus que ceux spécialisés par vocabulaire ;
  - la plupart des modèles ont un bon compromis cache à ~2× le nombre d'experts actifs.
- **Cache-Aware Joint Router Adaptation for Memory-Efficient MoE Inference** (arXiv:2609.04895) :
  - Temporal Router (prédit la réutilisation d'un expert dans la même couche entre tokens) et Spatio-Temporal Router (utilise le hidden state du prédécesseur causal pour affiner le cache avant l'accès à la couche cible) ;
  - préserve la règle Top-K native ; sur Qwen3 : +1,15 à 18,03 points de hit rate ajusté, −4,6 à −53,3 % de trafic vs le meilleur baseline de prefetching ; GPT-OSS compétitif mais dépendant de la tâche ;
  - entraînement auxiliaire seul = gains modestes ; joint post-training = gros gains (donc pas directement applicable au modèle gelé).
- **Sticky Routing** (arXiv:2607.08780) :
  - perte de consistance différentiable `λ‖g_t − g_{t−1}‖²` au pré-entraînement ;
  - sur petits modèles (8,8 M et 22 M) : switch rate −59 %, misses cache ÷3,92, perplexité améliorée de 4,1 % à λ=0,05 ; fine-tuning post-hoc ReMoE inefficace (<0,5 % de changement) ;
  - non applicable à un modèle figé, mais explique que la localité se joue à l'entraînement.
- **PSR (Prefetch-Steered Routing)** (arXiv:2610.34721) :
  - routage conditionné à un cache logique déterministe avec bonus sur les experts prédits par le routeur de la couche suivante ;
  - 2,2–2,3× vs routage exact + LRU sur OLMoE (50 %/25 % de résidence), 1,9× sur Moonlight-16B-A3B ; le routage est modifié → **approximatif**, pas pour nous.
- **Read-ME** (arXiv:2410.19123, NeurIPS 2024) :
  - routeur découplé de la couche, un seul réseau de gating pour toutes les couches (pre-gating) ; montre que les décisions de routage entre couches adjacentes sont très corrélées (matrices de transition quasi déterministes sur Mixtral) ;
  - utile conceptuellement, mais nécessite de refactoriser le modèle (pas applicable à un checkpoint figé).
- **MoE-GPS** (arXiv:2506.07366) :
  - guide le choix du prédicteur pour la duplication dynamique d'experts en load balancing ; « distribution-only prediction » plus efficace que token-to-expert ; +23 % de perf sur Mixtral MMLU ;
  - concerne surtout le serving distribué multi-GPU.
- **CoMoE** (arXiv:2508.09208) :
  - optimisation conjointe agrégation d'experts + offloading edge ; prédicteur MLP 2 couches utilisant experts courants + embedding + features contextuelles pour `(l+1)`.
- **DAOP** (arXiv:2501.10375) :
  - offloading data-aware, pré-calcul CPU des experts prédits pour la couche suivante, allocation dynamique CPU/GPU selon le pattern d'activation ; « graceful degradation » (approximatif).
- **DuoServe-MoE** (arXiv:2509.07379) :
  - découplage préfill/décode : préfill avec pipeline CUDA deux flux recouvrant prefetch et calcul non-MoE ; décode avec prédicteur léger par couche entraîné hors-ligne (popularité + affinité inter-couches + chemins d'activation) ;
  - TTFT jusqu'à 5,34×, latence end-to-end jusqu'à 7,55×.
- **MoE-APEX** (ASPLOS 2026) :
  - offloading à précision adaptative (remplacement d'experts manquants par variantes basse précision), prefetching adaptatif par couche, cache cost-aware ; 1,34–9,75× ; **lossy** (précision mixte).

### 5.3 Prédiction multi-pas et décodage spéculatif

- **SeqMoE** (arXiv:2609.12978) :
  - prédiction comme **seq2seq** sur l'état d'activation Full-layer par pas de génération, backbone **Mamba2** (état récurrent compact) ; entraînement ranking + KL + scheduled sampling ; rollout récursif multi-pas ;
  - top(k+3) recall : 90,90 % Qwen3, 88,39 % Qwen3.6, 90,76 % GPT-OSS, **85,81 % DeepSeek-V4-Flash** ; Seq-8 rollout ne perd que 3,58 points vs Seq-1 ;
  - **Belady probabiliste** pour l'éviction (score de rétention = moyenne pondérée des probabilités prédites sur c pas) ;
  - **scheduling de préchargement par deadlines** (matroïde glouton, EDF) ;
  - 96,97 % de hit rate à 45 % de résidence vs 88,5 % pour LRU ; 80,22 % des perfs full-load vs 51,50 % FreeToken et ≤28 % autres ; prévision utilisée aussi pour l'éviction (CacheOnly ablation > politiques d'historique).
- **Diff-MoE** (SC 2025) :
  - prédicteur GRU en ligne pour la couche suivante ; précharge 1 expert si batch ≤4, 2 au plus sinon ; prédire plusieurs couches à l'avance nuit quand le batch grandit (bande passante limitée) ;
  - top-1 accuracy 56,3 % à batch 1, mais >90 % top-1/top-2 pour batch ≥16 (agrégation des distributions).
- **SP-MoE** (arXiv:2510.10302) :
  - prefetching spéculatif utilisant les hidden states du draft model + gates du modèle cible ;
  - similarité draft/cible attention jusqu'à 94,6 % (DeepSeek-Lite), top-1 expert ~88–89 % ;
  - politique de **cutoff layer** pour borner la profondeur de prefetch ; pipeline avec threads async ; 1,07–3,5× TPOT vs baselines SD + offloading ; alerte sur sur-préchargement et tokens rejetés qui gaspillent la bande passante.
- **SPECMOE** (workshop 2026) : même principe draft→target gates pour prefetch avant verification.
- **DraftExpert** (arXiv:2607.24434) :
  - self-speculative fixed-footprint `shared + top-1 + un draft expert par couche` (distillé depuis le MoE cible gelé : résiduel, logits/tokens, accord de routeur) ;
  - acceptation 84–87 %, prefetch hit 86–88 %, 1,45× de débit ; vérification finale exacte ;
  - objective : *accepted tokens per expert-set expansion* ; confidence-expansion truncation et target-expert prefetch.
- **EcoSpec** (arXiv:2607.12696) :
  - sélection de draft consciente du coût d'activation des experts (évite l'« expert scattering ») ; prédicteur léger + buffer d'experts dynamique ;
  - jusqu'à 1,62× sur DeepSeek-V3.1 / Qwen3-235B / GPT-OSS-120B ; règle de vérification cible inchangée.
- **SpecFit** (arXiv:2610.15417) :
  - choisit le sous-arbre de draft vérifié maximisant le débit prédit ; l'union des experts activés par le sous-arbre est une fonction **monotone sous-modulaire** couvrante ; recherche exacte sur sous-arbres fermés par ancêtres ;
  - +21,6 % / +7,0 % vs EAGLE-3 à cache égal, 1,72–1,97× vs EAGLE-3 vanilla ; sans entraînement ; le modèle cible non modifié vérifie exactement.
- **AcceptMoE** (arXiv:2608.02989) :
  - ensembles d'experts vérificateurs auto-dimensionnés pondérés par « commitment-weighted demand » + pruning sensible à la résidence ;
  - restreint le routage des tokens à un ensemble éligible → **modifie le calcul cible** (pas lossless).
- **Cascade** (arXiv:2506.20675) :
  - spéculation guidée par l'utilité (ratio gains de tokens / coût de vérification), désactivation dynamique et choix de `K` par tests courts ;
  - limite le slowdown à 5 % (vs 1,5×) et +7–14 % vs K fixe.
- **Specter / MoE-SpeQ** (arXiv:2511.14102) :
  - draft model quantifié multi-pas pour organiser les mouvements d'experts avant vérification ;
  - acceptation élevée (jusqu'à 99 % DeepSeek-V2-Lite), 1,50× (max 1,88×) TPOT ; le draft quantifié sert d'oracle de prédiction, la vérification cible doit rester exacte.
- **CCAMoE** (arXiv:2611.28550) :
  - « cache-only drafting » réutilisant les experts cibles résidents pour générer les propositions et les hints de routage, sans poids draft séparés ;
  - mises à jour de cache guidées par le draft + contrôle de longueur de draft conscient du coût ; jusqu'à 2,33× vs baselines sur Qwen3-30B-A3B et DeepSeek-V2-Lite.
- **MoE-Spec** (arXiv:2602.16052) :
  - budget d'experts fixe par couche pendant la vérification : ne charge que les experts qui contribuent le plus, jette la longue traîne ;
  - 10–30 % de débit en plus qu'EAGLE-3 à qualité comparable ;
  - supprimer des experts modifie le calcul cible → **lossy** ; utilisable pour le budget de prefetch/draft, pas pour la vérification exacte.
- **SPICE** (arXiv:2608.21240) :
  - draft aligné sur le MoE cible + **adaptive lookahead** avec arrêt anticipé sur seuil de confiance ;
  - en cas de miss : approximation par shared expert + surrogates LoRE pour les misses peu confiants ; travail résiduel exact exécuté sur CPU en parallèle ;
  - jusqu'à 3,12× TPOT sur DeepSeek-V2-Lite / Qwen2-57B-A14B ; partie approximation lossy, mais l'orchestration CPU des misses exacts et le lookahead confiance sont réutilisables.
- **SpecMoEOff** (arXiv:2508.21706) :
  - décodage spéculatif pour cacher la latence d'offloading, attention CPU chunkée, optimisation des hyperparamètres de spéculation ; jusqu'à 2,5× de débit vs MoE-Lightning.

### 5.4 Éviction, cache, admission, offloading

- **SpecMD / Least-Stale** (arXiv:2602.03921, ICML 2026) :
  - MoE access suit l'ordre séquentiel des couches, pas la récence temporelle ; Least-Stale sépare file « stale » (passe précédente) et « current » (passe en cours) ;
  - jusqu'à 85× moins de collision misses que LRU à 1 % de capacité, >88 % de hit à 5 % de cache OLMoE, −34,7 % TTFT ;
  - attention : d'après arXiv:2608.07911, sans prefetching Least-Stale dégénère en LRU ; et le replay naïf peut gonfler les écarts.
- **Fewer Expert Transfers Without Changing Routing** (arXiv:2611.15842) :
  - copie CPU→GPU réelle sur OLMoE-1B-7B (L40S) : LRU = 38,3 tok/s, 9,6 copies/token, NLL baseline ;
  - **farthest-future eviction** = 42,5 tok/s, 4,6 copies/token (**2,1× moins**), NLL identique, à **3,5 %** de l'optimum ;
  - **16 tokens de lookahead** récupèrent **96 %** de la réduction ; règles basées sur le passé seulement **27 %** ;
  - toute politique qui fixe un ensemble d'experts pour accélérer (Dwell-16/64, static, learned) augmente la NLL d'au moins **0,067 nat** ;
  - conclusion : optimiser l'éviction, pas le routage ; le signal « prochaine utilisation » est la bonne cible.
- **Who Should Own the Expert Cache? Kernel-Managed Tiering for Trillion-Parameter MoE Inference** (arXiv:2608.12103) :
  - pool experts 1,45 To sur GH200 ; page cache OS 75,3 % de demande servie à C=256 Go vs arena utilisateur 74,6 % ; à 128 Go : 55,4 % vs 57,0 % ;
  - **PILOT** (prédicteur one-layer lookahead, poids de gate de la couche suivante) : recall **64,7 %** en décodage, mais **1–84 % selon la couche** ; récurrence token précédent 32–36 % ;
  - prédiction plus profonde = erreurs cumulées ; **cibler les couches bien prédites** et supprimer les hints des couches mal prédites ;
  - livraison **advisory readahead** > worker bloquant : oracle advice 1,134→1,077 s (−5,0 %), PILOT advice 1,131 s (+0,3 %, dans le bruit) ; lectures bloquantes écrasées avant usage ;
  - Belady 62 % de hit vs LRU 44 % à B=32.
- **Cache Management for Mixture-of-Experts LLMs** (arXiv:2509.02408, Euro-Par 2025) :
  - problème de **layered paging** ; bornes de ratio compétitif ;
  - toute allocation fixe par couche a un ratio compétitif non borné ; LRU-like a de bonnes garanties ; extension de LRU par couche bat LRU standard sur traces réelles/synthétiques.
- **Reproducible Evaluation of MoE Expert Caching** (arXiv:2608.07911v4) :
  - trois axes d'évaluation qui changent les conclusions : replay event-atomic vs séquentiel (gonflement 27–29 % des politiques récence), contamination des workloads (prompts au même template), régimes de fonctionnement ;
  - après correction : écart stable à l'optimum offline **44,2–45,9 %** ; **84,3–96,6 %** de l'écart attribuable à savoir quel expert résident sera utilisé le plus loin dans le futur ;
  - prédicteur causal de next-use : −11,4 % de l'écart (pire que LRU/LFRU) ; LRU/LFRU choisissent le bon victim 20,6–22,1 % du temps vs 2,4 % aléatoire.
- **FlashMoE** (arXiv:2601.17063) :
  - offloading SSD des experts par couche/unité ; cache ML combinant récence et fréquence pour approcher Belady ;
  - +51 % de hit rate vs LRU/LFU, 2,6× de speedup ; démarrage 4× plus rapide que llama.cpp, 6,8× vs Fiddler/DAOP ;
  - observation : les experts évincés par LRU sont réutilisés 34,2 % du temps dans les 5 pas suivants (Belady 0,1 %) ; LRU bat LFU ~56 % du temps sur Qwen3-30B-A3B.
- **APRO-MoE** (arXiv:2612.16084) :
  - base Q4 de tous les experts résidente + raffinement Q8 depuis SSD ; historique de routage à décroissance exponentielle `H=8192` tokens ; seuils de couverture `θ1=θ2=0,015` ;
  - gains énormes (10–20,9× prefill, 2,1–2,6× decode ; lectures SSD 21–88× moins que baselines ; 19,75×/9,86× à concurrence 16) ;
  - qualité Qwen3.5-122B : 87,43 % MMLU vs 87,72 % Q4 uniforme (−0,28 pt), HellaSwag 86,33 % vs 86,47 % ;
  - nested representation : upgrade 7 MiB vs 11,5 MiB (−39,13 %), stockage total −27,85 %, lectures −27–40 % ;
  - **lossy** (quantification Q4/Q8) ; idée réutilisable : estimateur de demande à demi-vie exponentielle pour la priorité d'admission/éviction.
- **Ferry** (arXiv:2612.14885, 9 déc. 2026) :
  - **lossless** ; trois composants : (1) lookahead cache combinant historique d'accès décroissant + prévisions next-step ; (2) window-aware prefetcher mesurant en ligne la fenêtre de recouvrement et ajustant la profondeur ; (3) transport pipeline avec compression **lossless LCET** (68–69 % de la taille BF16, décompression GPU recouvrée avec le transfert) ;
  - 1,18–2,95× débit de décodage vs meilleur baseline (vLLM, llama.cpp, DeepSpeed, MoE-Infinity, Diff-MoE) en batch 1–32 ; TTFT −34 % en moyenne ;
  - ablation : WARP prefetch ajouté à LRU = +66 % ; compression + prefetch = 1,68× vs produit 1,59× ;
  - profondeur optimale 2 en poids bruts, 3 avec LCET ; 1 sur Mixtral.
- **APEX** (arXiv:2608.11688) :
  - prefetch router avant l'attention dans la même couche ; **budget adaptatif par token** `top-(k+δ̂(x))`, `δ̂` sélectionné par CDF logistique ordinale apprise pour une probabilité de couverture τ ;
  - mode « correctness-preserving » exact (lossless) et mode « stall-free » approximatif ;
  - >99 % d'overlap accuracy ; latence/token −26 %, EDP −41 % ; distillation KL du routeur (10 min–1 h).
- **SAEM** (arXiv:2608.21614) :
  - gestion des experts par **étapes de raisonnement CoT** : détection des transitions, cache stage-aware, expert-aligned token repacking, exécution in-situ CPU des experts rarement activés ;
  - 1,33× de débit moyen, 1,54× avec calibration alignée sur le workload.
- **MoEpic** (arXiv:2509.08342) :
  - split des experts en segments haut/bas, politique de cache **LCP**, prefetch couche suivante (dernière couche du token précédent pour la couche 0) ;
  - TTFT 1,21–1,80× mieux vs baselines, TPOT −37,5 à −65,7 % ; le split peut être lossless si l'accumulation exacte est conservée.
- **FineMoE** (arXiv:2502.05370, EuroSys 2026) :
  - patterns d'activation fins au niveau itération + indices sémantiques du prompt ; lossless serving (pas de modification modèle) ;
  - −47 % de latence, +39 % de hit rate vs SOTA (Mixtral, Qwen1.5, Phi-3.5).
- **OD-MoE** (arXiv:2512.03927) : voir §5.2.
- **PRED-MoE** (SIGCOMM 2026 poster) :
  - prédicteur léger pour prefetching et classement d'éviction par probabilité d'activation future ;
  - jusqu'à 3,02× TPOT vs vLLM et 28,62× vs HuggingFace sur Qwen3-30B-A3B/MMLU-Pro.
- **Director** (arXiv:2607.08782, INFOCOM 2026) :
  - placement proactif d'experts en serving distribué : prédicteur cascade léger ou réplique basse précision pour les patterns de la requête entrante ; migration pendant phases compute-bound ; optimiseur d'approximation `(1+ε)` ; latence end-to-end −11 à −55 %.
- **PACER** (arXiv:2612.02987) :
  - prefetch/cache d'experts sur HBF (High Bandwidth Flash) « resource-aware » : n'utilise que la bande passante HBM laissée inactive, la capacité HBM non occupée par le KV cache, et les lectures flash économisées par le cache HBM ;
  - runtime avec cache HBM « hint-protected » (protège les experts préchargés jusqu'à la fin des kernels de leur couche) ; contrôleur matériel : copy-preserving read, write throttling, lifetime control ;
  - avertissement : un prefetcher parfait n'aide qu'au batch 1 (+10,7 %) ; à batch 16, seulement **9–12 %** des transferts préchargés servent une lecture réelle sur 3 modèles/5 et le débit devient <1× ;
  - 1,46× / 3,56× en moyenne vs FLINT/H3 (max 2,71×/7,97×).
- **SSD-LLaMA** (arXiv:2609.18110) : voir §7.1.
- **Dual-Blade** (arXiv:2604.26557) : voir §7.1.
- **Flat KV Cache Storage Architecture** (arXiv:2610.38355) : voir §7.1.
- **ITME** (arXiv:2606.12556) : voir §7.1.
- **HBF Sucks?** (arXiv:2608.11668) : voir §7.1.
- **SSD Offloading ... Considered Harmful in Energy Efficiency** (arXiv:2508.06978) :
  - offloader des experts MoE sur SSD augmente l'énergie par token jusqu'à ~12× vs HBM ; le prefetching masque la latence mais pas le coût énergétique ; il faudrait ~10× moins d'énergie de lecture flash pour rendre le SSD énergétiquement viable.

### 5.5 Méthodes approximatives / lossy à connaître mais à éviter

| Méthode | Pourquoi ce n'est pas lossless |
|---|---|
| APRO-MoE (2612.16084) | Quantification Q4/Q8 avec raffinement |
| SliceMoE (2512.12990) | Précision dynamique par slices/bits (AMAT) |
| PagedMoE (2611.03173) | Précision dynamique par token 1–8 bits |
| MoE-APEX (ASPLOS 2026) | Précision mixte adaptative |
| CECAR (2611.20119) | Routage co-conscient du cache / réassignation de poids |
| PSR (2610.34721) | Bonus de logits sur experts résidents |
| SMoE (2508.18983) | Substitution d'experts bas-score par experts résidents similaires |
| BuddyMoE (2511.10054) | Substitution par « buddy experts » |
| AcceptMoE (2608.02989) | Restriction du routage à un ensemble éligible |
| MoE-Spec (2602.16052) | Suppression d'experts de la vérification |
| SPICE (2608.21240) | Approx. des misses peu confiants par shared/LoRE |
| Sticky MoE (2607.08780) | Modifie le routage à l'entraînement |
| MoE-CORE mode substitution | Remplacement d'experts near-boundary |

---

## 6. Papiers « systèmes » multi-machines, Thunderbolt, mémoire pair

### 6.1 « MiniMesh: Breaking Interconnect, DVFS, and Routing Walls for Distributed LLM Inference on Commodity Apple Silicon Clusters » — arXiv:2612.03838

- 7 × Mac mini M4 16 GB, modèles dense 27 B q8 (27,48 GiB) et sparse MoE 35B-A3B 4 bits (19,03 GiB).
- Trois murs :
  1. **Falaise Thunderbolt 4** : le forwarding L3 macOS fait chuter les liens 1-saut de 11,01 Gbps à **424–186 Mbps** (25,9–59,1×), plus lent que Gigabit Ethernet (915 Mbps).
  2. **DVFS GPU M4** : effondrement après 6–7 ms d'inactivité dans le pipeline (1577 → 799 MHz à 7 ms ; 2,26–2,67× Stage-1, 5,39× à 850 ms) ; le tensor parallelism naïf devient pire que le pipeline parallelism (2,03 tok/s).
  3. **Shift de routage préfill → decode** : les Top-16 experts du préfill ne capturent que **28,6 % ± 4,5 %** des dispatchs decode par prompt (**12,5 %** poolés sur 40 prompts publics) ; l'expert parallelism gonfle le trafic réseau decode de **91,8×**.
- Solution MiniMesh : anneau 100 % 1-saut `1 Draft + (TP=2 × PP=3)`, **Single-Pass Snapshot Rollback** pour la vérification `(K+1)` (commit sans relecture de poids en 0,15–0,64 ms/round), decode-only GPU keep-warm, admission UMA conservatrice.
- Résultats : 9,35 ± 0,11 tok/s sur 27B q8 (2,64× vs stock TB4), 23,63 ± 0,24 tok/s sur 35B-A3B (1,55× vs PP=7, 13,96× vs EP=7), **100 % de parité bit-à-bit** dans la topologie, mêmes pass rates HumanEval.
- **Pour Athena :** notre TCP sur `thunderbolt0` (33–90 µs) ne souffre pas de la falaise macOS ; le point routage préfill→decode modère l'idée de se fier au préfill (mais notre trace montre 35–39 % de réutilisation des experts admis, 74 % pour count≥5) ; le keep-warm et le rollback sans relecture de poids sont des principes utiles.

### 6.2 « Harvest: Opportunistic Peer-to-Peer GPU Caching for LLM Inference » — arXiv:2602.00328

- Utilise la mémoire GPU d'un pair (interconnexion P2P haute bande passante) comme **tier de cache transitoire** pour poids experts et KV cache, au lieu de la DRAM hôte via PCIe.
- Réduit la latence de transfert d'experts MoE jusqu'à **~10×** et améliore le débit end-to-end de **1,5–2,0×** (Qwen, Phi-3.5) ; latence KV jusqu'à **5,65×** mieux que l'offload CPU.
- Préserve la correction, sans modification du code modèle.
- **Pour Athena :** concept applicable si on veut servir des experts depuis la mémoire du pair plutôt que le SSD ; mais nos ~5–6 GB de RAM libre par nœud imposent un arbitrage avec le cache actuel ; lien ~2,1 GB/s ≈ SSD local, donc intérêt surtout pour éviter l'usure/les pics SSD.

### 6.3 « DWDP: Distributed Weight Data Parallelism for High-Performance LLM Inference on NVL72 » — arXiv:2604.01621

- Data-parallel sans collectifs : attention répliquée sur chaque rang, experts partitionnés entre pairs, récupération on-demand des experts manquants depuis les GPU pairs avec prefetch asynchrone.
- DeepSeek-R1 sur GB200 NVL72 : **+8,8 %** TPS/GPU à TPS/user comparable (20–100 TPS/user, 8K in / 1K out).
- Efficace quand la bande passante pair est élevée et la fenêtre de calcul par couche suffisante (surtout en phase contexte).
- **Pour Athena :** même famille d'idée que Harvest ; possible si on ajoute du cache d'experts sur le pair.

### 6.4 « Pooling a Tablet and a Workstation Over Thunderbolt to Run a 177B Model » (blog, sept. 2026)

- RTX A6000 48 GB + ROG Flow Z13 (Strix Halo 128 GB)via USB4 ; Qwen3.8-Flash-Next 177B, 262144 contexte, ~30 tok/s, mais le câble ralentissait par rapport au split local à cause du RPC/placement ; lessons : ordre des devices `-ts` inversé, seul le dernier `-ot` est pris en compte, `--fit off` casse l'offload RPC.
- Hors littérature académique mais utile comme retour d'expérience pratique Strix Halo + Thunderbolt.

### 6.5 Projets open source alignés Strix Halo / USB4

- **`hyukudan/strix-halo-usb4-driver`** : patchs Linux 7.3 transformant les contrôleurs USB4 natifs de deux Strix Halo en DMA direct : USB4STREAM (`/dev/tbstreamN`), DMA-BUF GPU-to-GPU, ~**37 Gb/s par direction** sur deux câbles USB4 40 Gb/s avec 4 streams, ~**8,35 µs RTT** pour 64 B, ~34 Gb/s dans le moteur d'inférence pour gros transferts. Testé sur une paire de machines Ryzen AI Max+ 395 ; expérimental.
- **`uv-genai/gufo-tp`** : fork Gufo avec **TP=2 RDMA sur deux Strix Halo** (USB4/Thunderbolt deux câbles strippés, ~37 Gb/s mesurés, ou InfiniBand/RoCE v2) ; Qwen3.8-Flash-Next Q4/Q8 ; v0.35.0 TP2.
- **`ayysasha/Strix-halo-dual-optimized`** : vLLM TP=2 sur 2 Strix Halo via USB4, tuning IP-over-Thunderbolt de ~65 µs à ~8 µs, kernel MoE fusionné, serving sérialisé.
- **`visorcraft/strix-halo-llm-perf`**, **`sybil-solutions/framework-research`** : benchmarks llama.cpp/Vulkan/ROCm, RPC distribué deux hôtes, note `-dio` nécessaire pour éviter les hangs de chargement ; ~9,4 Gbps effectif en RPC USB4.
- Rappel AMD : cluster 4 × Framework Desktop via Ethernet 5 Gb/s, Kimi K2.5 375 GB à ~9,45 tok/s en Q2_K_XL ; le lien n'a pas besoin d'être très rapide pour un split par couches, mais le TTFT long est douloureux.

---

## 7. Papiers NVMe / SSD / KV cache pour notre régime

### 7.1 « SSD-LLaMA: SSD-Native Inference for Trillion-Parameter MoE at 1+ Token/s on a Consumer PC » — arXiv:2609.18110

- **Exécute chaque expert sélectionné, sans pruning ni substitution** → lossless.
- Hiérarchie native SSD → RAM → VRAM, pipeline I/O expert dédié, « expert-pack », cache à trois niveaux, exécution hybride CPU-GPU équilibrée.
- Gains : prefill **1,52–4,19×**, decode **2,10–15,58×** vs baselines évalués ; >1 tok/s sur un modèle trillion-paramètres avec une seule RTX 5090 et ≤32 GB RAM.
- Note clé : pour GLM5.2, **seulement ~5 %** de la latence de transfert SSD peut être cachée derrière le calcul, car le transfert est bien plus long que le calcul d'une couche ; même un expert correctement prédit arrive souvent trop tard.
- Réduit le trafic I/O par token de 1,8× vs llama.cpp et 1,5× vs KTransformers.
- **Pour Athena :** soutient que la priorité est de **réduire les lectures** (préchargement, admission, éviction) plutôt que le prefetch profond ; nos experts 17,93 Mo / ~2,2 GB/s ≈ 8 ms sont cohérents avec cette conclusion.

### 7.2 « Dual-Blade: Dual-Path NVMe-Direct KV-Cache Offloading for Edge LLM Inference » — arXiv:2604.26557

- Deux chemins pour le KV cache : **page cache** ou **NVMe-direct** (adressage LBA contigu, bypass filesystem), choix dynamique selon la mémoire disponible ; pipeline parallèle adaptatif I/O ↔ DMA GPU.
- Prefill −33,1 %, decode −42,4 %, utilisation SSD 2,2×.
- **Pour Athena :** utile si des KV/prefix caches débordent sur SSD ; moins critique avec le KV global V4.1 à 890 B/token et le KV persistant ÷8.

### 7.3 « A Flat KV Cache Storage Architecture for LLM Serving » — arXiv:2610.38355

- Critique la hiérarchie DRAM/NVMe pour les workloads agentiques : le staging DRAM et l'éviction fragmentée bloquent la restauration SSD ; propose un layout **flat** sur SSD, préchargement sensible à la taille (HRRN) et ré-admission dans l'ordre d'arrivée.
- TTFT sous charge : 12,3 s Mooncake / 9,0 s Tutti → 4,95 s FlatCake.
- **Pour Athena :** pertinent si nos sessions longues/prefix cache déportent des blocs sur SSD.

### 7.4 « ITME: Inference Tiered Memory Expansion with Disaggregated CXL-Hybrid Memories » — arXiv:2606.12556

- Mémoire CXL-hybride byte-addressable pour étendre la capacité KV/prefix au-delà de la DRAM hôte ; prefetch DMA pipeliné multi-niveaux ; +35,7 % de débit vs CPU offloading, 1,80× vs NVMe-oF.
- **Pour Athena :** hardware spécifique, mais valide l'idée d'un tier mémoire dédié aux états persistants.

### 7.5 « HBF Sucks? A Full-Stack Characterization of High-Bandwidth Flash for KV-Centric LLM Serving » — arXiv:2608.11668

- Pour KV serving, HBF augmente la latence end-to-end de 2–5,5× et réduit le bonput SLO max de 1,1–2,7× vs SSD à capacité égale ; les writes HBF sont un piège (usure/thermique).
- **Pour Athena :** à garder comme garde-fou si on envisage un stockage flash haute bande passante ; notre problème actuel est plutôt l'usure/thermique du QLC de peer.

### 7.6 Autres systèmes proches

- **FluxMoE** (arXiv:2604.02715) : expert paging, PagedTensor (adressage virtuel stable + allocation physique dynamique sans modifier les kernels), hiérarchie mémoire compressée/DRAM, budget-aware residency planner qui priorise KV cache et buffers d'activation ; fenêtre de résidence glissante et prefetch `i+1`.
- **FreeToken** (arXiv:2608.16157) : serving edge-native, exécution adaptative à la bande passante, réutilisation d'état agentique, >20 modèles MoE, jusqu'à GLM-5.2 753 B sur une station de travail unique.
- **vExpert** (arXiv:2611.06057) : virtualisation du stockage expert HBM/DRAM sur cluster 8×H100 (DeepSeek-V3.1) ; +55 % d'équilibre de charge, jusqu'à +20 % de débit end-to-end.
- **MoE-GPS** (arXiv:2506.07366), **Director** (arXiv:2607.08782) : placement/duplication d'experts en serving multi-GPU.
- **SSD Offloading ... Considered Harmful in Energy Efficiency** (arXiv:2508.06978) : jusqu'à ~12× d'énergie par token avec offload SSD vs HBM ; le prefetching masque la latence mais pas l'énergie.

---

## 8. Synthèse comparative

### 8.1 Prédiction `n+1` et multi-pas

| Méthode | Type | Précision / rappel annoncé | Coût | Lossless comme hint ? |
|---|---|---|---|---|
| Router lens (2612.13265) | sans entraînement | ~83 % (77–89 %) / Athena 72,4 % r@6 | 1 GEMV + top-k / couche | oui |
| FATE (2502.12224) | gate-in sans entraînement | 78,8 % exact ; 97,15 % avec seuil 75e pct | léger | oui |
| ProMoE (2410.22134) | MLP 2 couches/layer | 84,7 % (CPU 200 µs) ; stride −5 % | ~2 M params/layer | oui |
| SpecPrefetch (2607.24787) | adaptateur low-rank | R@8 85–89 %, R@10 92–95 % | ~6,48 M params (30B) | oui |
| LLaPor/PreScope (2509.23638) | layer-aware | Top-4 94–99 % ; 0,12–0,48 ms/layer | 0,5–2,8 Mo/layer | oui |
| ExpertFlow (2410.17954) | Transformer all-layers | jusqu'à 95 % | plus lourd | oui |
| Pre-Attention (2511.10676) | 2 fonctions linéaires avant attention | 93–97,6 % | léger | oui |
| ST-MoE (2606.15453) | tables CCT+HT | 85 % annoncé ; Athena ~40–59 % | très léger | oui |
| MoE-Beyond (2508.17137) | Transformer multi-label | 97,5 % acc / 86,6 % F1 | moyen | oui |
| SeqMoE (2609.12978) | Mamba2 seq2seq multi-pas | 85,81 % DSV4 top(k+3) ; Seq-8 −3,58 pts | ~120–228 Mo prédicteurs | oui |
| Speculating Experts (2603.19289) | quasi-hidden state + estimateur | ~90 % recall@k hors premières couches | 17–45 M params | prédiction oui, exécution non |
| PILOT (2608.12103) | one-layer lookahead weights gate | 64,7 % recall, 1–84 % par couche | cache gate | oui |

### 8.2 Systèmes d'offloading / cache

| Papier | Lossless ? | Mécanisme clé | Gains annoncés |
|---|---|---|---|
| Ferry (2612.14885) | oui | lookahead cache + prefetch fenêtre + compression lossless | 1,18–2,95× débit, TTFT −34 % |
| APEX (2608.11688) | oui en mode exact | budget adaptatif `k+δ̂` par CDF | −26 % latence, −41 % EDP |
| Fewer Expert Transfers (2611.15842) | oui | farthest-future eviction | 2,1× moins de copies, 16-step 96 % |
| SSD-LLaMA (2609.18110) | oui | pipeline SSD 3 tiers, expert-pack | prefill 1,52–4,19×, decode 2,10–15,58× |
| MoE-CORE (2610.01950) | mode exact | RHAC, prefetch cross-layer borné, cache par couche | TPOT 38–44,8 ms vs 1269 ms |
| ProMoE (2410.22134) | oui | prédiction + prefetch chunké | 2,20× prefill / 2,07× decode |
| SpecPrefetch (2607.24787) | oui | adaptateurs low-rank + budget fenêtre | +8–20 % débit edge |
| FlashMoE (2601.17063) | oui | cache ML récence+fréquence, SSD | +51 % hit, 2,6× |
| MoEpic (2509.08342) | oui si split exact | split experts, cache LCP | TTFT 1,21–1,80×, TPOT −37–66 % |
| SAEM (2608.21614) | oui (CPU exact) | cache par étapes CoT, repacking | 1,33–1,54× |
| SeqMoE (2609.12978) | oui | Mamba2 seq2seq + Belady probabiliste + scheduling deadlines | 96,97 % hit @45 % |
| LLaPor/PreScope (2509.23638) | oui | prédicteur layer-aware + scheduler | +141 % débit, −74,6 % latence |
| FATE (2502.12224) | oui | gate-in + cache shallow-favoring | 4,1× decode / 4,5× prefill |
| MoE-CORE substitution / SMoE / BuddyMoE | non | substitution d'experts | gains mais lossy |
| APRO-MoE / SliceMoE / PagedMoE / MoE-APEX | non | quantification/précision adaptative | gains I/O mais lossy |

### 8.3 Systèmes 2 machines / Thunderbolt / NVMe

| Papier | Plateforme | Résultat clé | Pertinence Athena |
|---|---|---|---|
| MiniMesh (2612.03838) | 7 × M4 16GB TB4 | 9,35 tok/s 27B q8 ; 23,63 tok/s 35B-A3B ; parité bit-exacte | murs TB4/DVFS/shift routing ; keep-warm, rollback |
| Harvest (2602.00328) | GPU pairs P2P | expert transfer ~10×, e2e 1,5–2,0× | cache pair comme tier |
| DWDP (2604.01621) | GB200 NVL72 | +8,8 % TPS/GPU DeepSeek-R1 | experts distants on-demand |
| SSD-LLaMA (2609.18110) | RTX 5090 + 32GB RAM | 2,10–15,58× decode ; transfert SSD peu masquable | réduire reads d'abord |
| Dual-Blade (2604.26557) | NVMe direct KV | −33,1 % prefill, −42,4 % decode | KV/prefix sur SSD |
| FlatCake (2610.38355) | SSD KV flat | TTFT 12,3→4,95 s | sessions longues |
| USB4STREAM driver | 2 Strix Halo | ~37 Gb/s/dir, 8,35 µs RTT, DMA-BUF | transport alternatif à TCP |
| gufo-tp | 2 Strix Halo | TP2 RDMA, ~37 Gb/s | TP=2 sur Strix Halo |

---

## 9. Plan d'action recommandé pour Athena

### Priorité 0 — hygiène et instrumentation
- Garder `ATHENA_PRED_PROBE=0` par défaut (fait) ; étendre la sonde au préfill / batch décode si utile pour comparer les régimes.
- Mettre en place un simulateur **event-atomic** du cache (inspiré arXiv:2608.07911) plutôt que le replay séquentiel actuel ; valider sur conversations distinctes.
- Surveiller les rereads/`pf_rereads` par tour dans `/health` ; ajouter éventuellement un compteur de lectures par couche.

### Priorité 1 — éviction future-aware (gros gain attendu)
1. Tester une politique **farthest-future approchée** / score de fenêtre 16–64 tokens (Fewer Expert Transfers, SeqMoE Belady probabiliste) au lieu du LFU-LRU statique actuel.
2. Combiner avec un historique d'accès **à décroissance exponentielle** (Ferry lookahead cache) pour éviter que les fréquences LFU anciennes ne bloquent le cache.
3. Protéger les experts de la passe courante (Least-Stale / current queue) pour éliminer les rereads intra-passe.
4. Envisager un prédicteur de type MLP/Mamba léger multi-pas (SeqMoE/MoE-Beyond) entraîné sur nos propres traces pour scorer la fenêtre ; commencer par un simple modèle linéaire/MLP sur features de routage + pop + âge.

### Priorité 2 — prefetch `n+1` par router lens
- Utiliser la carte de précision par couche mesurée (§3.4) : cibler les couches à r@6 élevé (ex. L29–L38 ~0,8–0,9), limiter ou désactiver le prefetch sur les couches faibles (L1–L3, L15–L16).
- Budget adaptatif : commencer par top-1/2 experts **propres au rang** par couche, avec seuil de confiance ; adopter une logique type APEX (`k+δ̂` par CDF) et fenêtre type Ferry/MoE-CORE.
- Pour le batch DSpark (K tokens vérifiés), agréger les prédictions sur les K tokens (comme un batch) et prioriser les experts union ; attention à PACER : ne pas précharger au-delà de la fenêtre de recouvrement, surtout avec K > 1.
- Comparer en live sur conversations distinctes ; mesurer reads, misses, hits, tok/s, prefill.

### Priorité 3 — DSpark et prédiction des experts du bloc vérifié
- Vérifier si notre drafter expose la **confidence head** DSpark ; l'utiliser pour le choix de `K` (SpecPilot) et pour moduler la profondeur de prefetch par position du draft.
- Pendant le draft, prédire les experts cibles du bloc de vérification (style SP-MoE / SPECMOE) à partir des hidden states du draft + gates cibles ; précharger les experts manquants avant le verify, sans jamais modifier la vérification exacte.
- Explorer EcoSpec/SpecFit pour choisir/ tronquer le sous-arbre de draft selon l'union d'experts (SpecFit est sans entraînement et laisse le vérificateur exact intact).

### Priorité 4 — Engram et entrées/sorties
- Profiter de l'adressage déterministe : prefetch des lignes Engram du prochain token (couches 1 et 14) pendant le calcul des blocs précédents ; évaluer un cache de lignes borné si le trafic de lignes devient un goulot.
- Vérifier si la centralisation rang 0 des lignes Engram reste optimale avec le transport TCP actuel ; comparer à un accès local si les tables étaient répliquées / un cache par rang.

### Priorité 5 — pistes système
- Conserver `--transport tcp` (33–90 µs, ~2,1 GB/s) ; ne considérer USB4 direct / USB4STREAM / TP2 RDMA que si le lien devient un goulot mesuré.
- Si les lectures SSD restent dominantes : examiner des idées de SSD-LLaMA (expert-pack, ordonnancement I/O par shard, cache à 3 niveaux) et de Dual-Blade/FlatCake pour le prefix/KV cache.
- Piste exploratoire : cache pair-à-pair (Harvest/DWDP) si on libère de la mémoire sur les nœuds, ou migration d'experts (Director) ; probablement après les gains cache/prédiction locaux.

---

## 10. Bibliographie

### DeepSeek-V4 / V4.1 / composants
- DeepSeek-AI, *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*, arXiv:2606.19348.
- DeepSeek-AI, *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*, arXiv:2609.19969.
- Xin Cheng et al., *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models* (Engram), arXiv:2601.07372.
- Xin Cheng et al., *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation*, arXiv:2607.05147.
- DeepSeek-AI, *mHC* (cité dans V4/V4.1), arXiv:2512.24880.
- DeepSeek-AI, *DeepSpec* (code DSpark/DFlash/Eagle3), `github.com/deepseek-ai/DeepSpec`.
- DeepSeek-AI, *Engram* (code), `github.com/deepseek-ai/Engram`.

### Prédiction / routage / préchargement
- Daize Dong et al., *How Predictable Is Expert Routing in MoE Models?*, arXiv:2612.13265 ; code `github.com/DaizeDong/moe-routing-predictability`.
- Zhiyuan Fang et al., *FATE: Fast Edge Inference of Mixture-of-Experts Models via Cross-Layer Gate*, arXiv:2502.12224.
- Ke Yang et al., *MoE-CORE: Coordinated Expert Offloading and Residency for Memory-Constrained MoE Inference*, arXiv:2610.01950.
- Jinwei Kong et al., *SpecPrefetch: Parameter-Efficient Expert Prefetching for Sparse MoE Foundation Models*, arXiv:2607.24787.
- Vivan Madan et al., *Speculating Experts Accelerates Inference for Mixture-of-Experts*, arXiv:2603.19289.
- Xiaoniu Song et al., *ProMoE: Fast MoE-based LLM Serving using Proactive Caching*, arXiv:2410.22134.
- *Pre-Attention Expert Prediction and Prefetching for Mixture-of-Experts Large Language Models*, arXiv:2511.10676.
- *CommitMoE: Efficient Fallback-Free MoE Inference with Offloading Under GPU Memory Constraints*, AAAI 2026 (OJAS 39454).
- *Plug-and-play lookahead gate (PPLG)*, ScienceDirect S092054892500025X (2025).
- Xin He et al., *ExpertFlow: Efficient Mixture-of-Experts Inference via Predictive Expert Caching and Token Scheduling*, arXiv:2410.17954 / arXiv:2510.26730.
- Enda Yu et al., *PreScope: Unleashing the Power of Prefetching for Resource-Constrained MoE Inference* / *LayerScope*, arXiv:2509.23638 (ICS 2026).
- Liujianfu Wang et al., *OD-MoE: On-Demand Expert Loading for Cacheless Edge-Distributed MoE Inference*, arXiv:2512.03927.
- Nishant Gavhane et al., *MoE-Beyond: Learning-Based Expert Activation Prediction on Edge Devices*, arXiv:2508.17137.
- Yingnan Zhao et al., *A Spatio-Temporal Expert Prefetching Framework for Efficient MoE-based LLM Inference* (ST-MoE), arXiv:2606.15453.
- *Patterns behind Chaos: Forecasting Data Movement for Efficient Large-Scale MoE LLM Inference*, arXiv:2510.05497 (ISCA 2026).
- Jingcong Liang et al., *Not All Models Suit Expert Offloading: On Local Routing Consistency of Mixture-of-Expert Models*, arXiv:2505.16056.
- *Cache-Aware Joint Router Adaptation for Memory-Efficient MoE Inference*, arXiv:2609.04895.
- Ali Kayyam, *Sticky Routing: Training MoE Models for Memory-Efficient Inference*, arXiv:2607.08780.
- Siming Huang, *Prefetch-Steered Routing: Deterministic Cache-Aware Expert Selection for Offloaded Mixture-of-Experts Decoding*, arXiv:2610.34721.
- Ruisi Cai et al., *Read-ME: Refactorizing LLMs as Router-Decoupled Mixture of Experts with System Co-Design*, arXiv:2410.19123 (NeurIPS 2024).
- Haiyue Ma et al., *MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing*, arXiv:2506.07366.
- *CoMoE: Collaborative Optimization of Expert Aggregation and Offloading for MoE-based LLMs at Edge*, arXiv:2508.09208.
- *DAOP: Data-Aware Offloading and Predictive Pre-Calculation for Efficient MoE Inference*, arXiv:2501.10375.
- *DuoServe-MoE: Dual-Phase Expert Prefetch and Caching for LLM Inference QoS Assurance*, arXiv:2509.07379.

### Éviction / cache / offloading
- Duc N.M. Hoang et al., *SpecMD: A Comprehensive Study On Speculative Expert Prefetching* / Least-Stale, arXiv:2602.03921 (ICML 2026).
- Pierre-Luc Bacon et al., *Fewer Expert Transfers Without Changing Routing: Expert Eviction for MoE Offloading*, arXiv:2611.15842.
- *Who Should Own the Expert Cache? Kernel-Managed Tiering for Trillion-Parameter MoE Inference*, arXiv:2608.12103.
- Spyros Angelopoulos et al., *Cache Management for Mixture-of-Experts LLMs*, arXiv:2509.02408 (Euro-Par 2025).
- Yu Zhang, *Reproducible Evaluation of MoE Expert Caching: Replay Semantics, Workload Contamination, and Operating Regimes*, arXiv:2608.07911.
- *FlashMoE: Reducing SSD I/O Bottlenecks via ML-Based Cache Replacement for Mixture-of-Experts Inference on Edge Devices*, arXiv:2601.17063.
- *SSD Offloading for LLM Mixture-of-Experts Weights Considered Harmful in Energy Efficiency*, arXiv:2508.06978 (IEEE CAL 2025).
- Wei Xiong et al., *APRO-MoE: Adaptive Precision Offloading for Efficient SSD-backed MoE Serving*, arXiv:2612.16084.
- Lingtao Tang et al., *Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading*, arXiv:2612.14885.
- Alish Kanani et al., *APEX: Adaptive Expert Prefetching for Memory-Efficient Edge MoE Inference*, arXiv:2608.11688.
- *SAEM: Stage-Aware Expert Management for Memory-Efficient MoE Inference in Chain-of-Thought Reasoning*, arXiv:2608.21614.
- *MoEpic* (adaptive expert split), arXiv:2509.08342.
- Hanfei Yu et al., *FineMoE / Taming Latency-Memory Trade-Off in MoE-Based LLM Serving via Fine-Grained Expert Offloading*, arXiv:2502.05370 (EuroSys 2026).
- *PRED-MoE: Prediction-Enhanced Expert Prefetching and Eviction for MoE Offloading*, SIGCOMM 2026 poster, DOI 10.1145/3789240.3830285.
- *Director: Accelerating Distributed MoE Serving via Online Proactive Expert Placement*, arXiv:2607.08782 (INFOCOM 2026).
- Geraldo F. Oliveira et al., *PACER: Accelerating Mixture-of-Experts LLM Inference on High Bandwidth Flash Memory via Resource-Aware Expert Prefetching and Caching*, arXiv:2612.02987.
- *MoE-APEX: An Efficient MoE Inference System with Adaptive Precision Expert Offloading*, ASPLOS 2026, DOI 10.1145/3779212.3790187.
- *CECAR: Cache & Expert Co-Aware Routing Accelerates On-Device Inference of MoE LLMs*, arXiv:2611.20119 (NeurIPS 2026).
- *SMoE: An Algorithm-System Co-Design for Pushing MoE to the Edge via Expert Substitution*, arXiv:2508.18983.
- *BuddyMoE: Exploiting Expert Redundancy to Accelerate Memory-Constrained Mixture-of-Experts Inference*, arXiv:2511.10054.
- *SliceMoE: Bit-Sliced Expert Caching under Miss-Rate Constraints for Efficient MoE Inference*, arXiv:2512.12990.
- *PagedMoE: Cross-Precision Expert Caching for Token-Level Dynamic Precision in SSD-Resident MoE Inference*, arXiv:2611.03173.
- *FluxMoE: Decoupling Expert Residency for High-Performance MoE Serving*, arXiv:2604.02715.
- *OD-MoE* already above.
- *Prefetch-Steered Routing* already above.

### Spéculatif / DSpark
- Liangkun Chen et al., *SP-MoE: Speculative Decoding and Prefetching for Accelerating MoE-based Model Inference*, arXiv:2510.10302.
- *SPECMOE: Speculative Expert Prefetching for Resource-Constrained MoE Inference*, ACM workshop 2026, DOI 10.1145/3861042.3862357.
- Dengke Han, *DraftExpert: Expansion-Aware Self-Speculative Decoding for End-Device MoE Inference*, arXiv:2607.24434.
- *EcoSpec: Less Experts, Faster Decoding: Cost-Aware Speculative Decoding for Mixture-of-Experts*, arXiv:2607.12696.
- *SpecFit: Not All Draft Tokens Cost the Same in Offloaded MoE Inference*, arXiv:2610.15417.
- *AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding*, arXiv:2608.02989.
- *Cascade: Utility-Driven Speculative Decoding for Mixture-of-Experts*, arXiv:2506.20675.
- *Specter / MoE-SpeQ: Speculative Quantized Decoding with Proactive Expert Prefetching and Offloading for Mixture-of-Experts*, arXiv:2511.14102.
- *CCAMoE: Cache-Conditioned Adaptive Inference for Offloaded MoE*, arXiv:2611.28550.
- *MoE-Spec: Expert Budgeting for Efficient Speculative Decoding*, arXiv:2602.16052.
- Yongxiang Lyu et al., *SPICE: Speculative Prefetching with Low-Rank Expert Surrogates and Heterogeneous Orchestration for MoE Inference Acceleration*, arXiv:2608.21240.
- *SpecMoEOff: Accelerating Mixture-of-Experts Inference by Hiding Offloading Latency with Speculative Decoding*, arXiv:2508.21706.

### Systèmes 2 machines / Thunderbolt / mémoire pair / NVMe
- YinChing Zhao et al., *MiniMesh: Breaking Interconnect, DVFS, and Routing Walls for Distributed LLM Inference on Commodity Apple Silicon Clusters*, arXiv:2612.03838.
- Nikhil Gopal, Kostis Kaffes, *Harvest: Opportunistic Peer-to-Peer GPU Caching for LLM Inference*, arXiv:2602.00328.
- Wanqian Li et al., *DWDP: Distributed Weight Data Parallelism for High-Performance LLM Inference on NVL72*, arXiv:2604.01621.
- Fangzhou Liang et al., *SSD-LLaMA: SSD-Native Inference for Trillion-Parameter MoE at 1+ Token/s on a Consumer PC*, arXiv:2609.18110.
- Bodon Jeong et al., *Dual-Blade: Dual-Path NVMe-Direct KV-Cache Offloading for Edge LLM Inference*, arXiv:2604.26557.
- *A Flat KV Cache Storage Architecture for LLM Serving*, arXiv:2610.38355.
- *ITME: Inference Tiered Memory Expansion with Disaggregated CXL-Hybrid Memories*, arXiv:2606.12556.
- *HBF Sucks? A Full-Stack Characterization of High-Bandwidth Flash for KV-Centric LLM Serving*, arXiv:2608.11668.
- *FreeToken: Efficient Edge-Native MoE Serving with Bandwidth-Adaptive Execution*, arXiv:2608.16157.
- Wenxun Wang et al., *vExpert: Virtualizing Expert Storage for Adaptive Load Balancing in Distributed MoE Inference*, arXiv:2611.06057.
- *Benchmarking LLM Inference on Desktop-Scale NVIDIA Grace Blackwell Clusters*, arXiv:2611.20289.
- `hyukudan/strix-halo-usb4-driver` (GitHub) — USB4STREAM / DMA-BUF pour deux Strix Halo.
- `uv-genai/gufo-tp` (GitHub) — TP=2 RDMA sur deux Strix Halo.
- `ayysasha/Strix-halo-dual-optimized` (GitHub) — vLLM TP=2 USB4.
- `visorcraft/strix-halo-llm-perf`, `sybil-solutions/framework-research` (GitHub) — benchmarks RPC/llama.cpp sur Strix Halo.
- Blog : *Pooling a Tablet and a Workstation Over Thunderbolt to Run a 177B Model* (sept. 2026).

### Notes et exclusions
- Certains papiers sont approximatifs ou lossy (voir §5.5) : à ne pas intégrer dans Athena tel quel.
- Les chiffres des papiers sont des mesures sur leurs modèles/hardwares respectifs ; ne pas les traiter comme des garanties pour DeepSeek-V4.1-Flash.
- Les gains hors-ligne de cache doivent être revalidés en **event-atomic** et sur conversations distinctes.
