# 分析データ

データは[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/main.html)のClothing, Shoes and Jewelry領域である。商品カテゴリ別の分析ではTops・Bags・Watchesを各5,000件、トップス4分類の比較では各分類2,000件を対象とした。

| ファイル | 変数・集計単位 |
|---|---|
| category_predictions.csv | category, prediction（0/1）, count |
| category_reasons.csv | category, reason（1〜5）, count |
| paper_risk_validation.csv | category, true_positive, false_positive, evaluated_predicted_positive, evaluated_predicted_negative |
| paper_reason_confusion_counts.csv | category, human_label, prediction, count |
| reason_confusion_counts.csv | Bagsのhuman_label（0〜5）, prediction（1〜5）, count |
| tops_subcategory_predictions.csv | sub_category, prediction, count |
| tops_subcategory_reasons.csv | sub_category, reason, count |
| top_risk_terms.csv | category, term, count |
| product_segment_reasons.csv | 商品ターゲットgender, category, reason, count |
| paper_term_comparison.csv | category, rank, llm_term, tfidf_term |
| provenance.json | 対象数、モデル、変数定義、集計元 |

要因ラベルは1=Size/Fit（サイズ・フィット感）、2=Color/Design（色・デザイン）、3=Quality/Damage（品質・破損）、4=Material/Comfort（素材・着心地）、5=Other/Unclear（その他・不明）である。人手評価の0は返品リスクなしを表す。Bagsの元データにある`label`列は要因分類の一致・不一致を示すため、返品リスクの正解ラベルと区別して扱う。

商品カテゴリ別の分析では、LLMによるリスク判定、要因分類、リスク表現の抽出結果をCSVに保存し、カテゴリ別に集計した。トップス4分類のレビュー件数はNotebookで集計した。人手評価では、Tops・Watchesの集計表から混同行列と評価指標を算出した。Bagsでは個別の評価データも再集計し、集計表との一致を確認した。LLMとTF-IDFの比較には、各手法で抽出した上位5語を用いた。
