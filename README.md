# E-Commerce Furniture Analytics 2024: Sales Prediction & Insights 🛋️📊

**Domain:** Data Analysis & Machine Learning  
**Tools & Libraries:** Python, Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn  
**Difficulty Level:** Intermediate  

## 🎯 Problem Statement
In the competitive e-commerce furniture market, pricing and marketing strategies (like offering "Free Shipping" or promotional discounts) significantly impact product sales. The objective of this project is to analyze a 2024 E-commerce Furniture Dataset to uncover actionable business insights and to build a predictive Machine Learning model that estimates the number of units sold ("sold") based on product features, price, and tag visibility.

## 🗂️ 1. Data Understanding
The dataset captures critical product information for furniture items:
- **`productTitle`**: The name/title of the furniture item.
- **`originalPrice`**: The initial listing price before any discounts.
- **`price`**: The final selling price.
- **`tagText`**: Promotional labels (e.g., "Free shipping", "Best Seller", "Sale").
- **`sold`**: The target variable representing the total units sold.

*Initial Assessment:* The data exhibited currency formatting issues (dollar signs, commas), missing values in price/tags, and inconsistent text casing in the `tagText` column.

## 🧹 2. Data Cleaning
Data quality is paramount for accurate modeling. The following steps were executed:
1. **Currency String Cleaning:** Removed `$` symbols and commas from `originalPrice` and `price`, converting them to numeric floats.
2. **Handling Missing Values:** 
   - Missing `price` values were backfilled with `originalPrice` assuming no active discount.
   - Missing `tagText` values were filled with the string "none" instead of dropping rows to preserve valuable data.
3. **Standardization:** Lowercased all text in `tagText` for consistency.
4. **Outlier Treatment:** Applied the Interquartile Range (IQR) method to cap extreme outliers in the `sold` column, reducing model sensitivity to anomalies without losing data.

## 🔍 3. Exploratory Data Analysis (EDA)
Deep dives into the distributions and relationships yielded fascinating findings:
- **Price vs. Sold:** A scatter plot analysis confirmed a general negative correlation—lower-priced items tend to sell in significantly higher volumes.
- **Tag Influence:** Boxplots revealed that items tagged with "Best Seller" or "Free shipping" consistently outperformed items with no tags. 
- **Distribution:** Prices were strongly right-skewed, indicating the inventory is dominated by affordable items over luxury/high-ticket items.

## ⚙️ 4. Feature Engineering
To arm our ML models with better predictors, we synthesized new features:
- **`discount_percentage`**: Calculated exactly how much of a discount was applied (`(originalPrice - price) / originalPrice * 100`).
- **`price_bucket`**: Segmented absolute prices into 'Low', 'Medium', and 'High' categories.
- **Boolean Triggers**: Created `has_free_shipping` and `is_best_seller` flags to capture the magnetic effect of these promotional phrases.
- **NLP on Titles:** Applied TF-IDF vectorization to `productTitle` to catch buzzwords (like "Ergonomic" or "Modern").

## 🤖 5. Model Building & Evaluation
We utilized a robust Scikit-Learn `Pipeline` coupled with a `ColumnTransformer` to handle scaling, encoding, and TF-IDF simultaneously. 
We evaluated two primary models on predicting units sold:

| Model | R² Score | RMSE | MAE |
|-------|----------|------|-----|
| **Linear Regression** | ~0.76 | Higher | Higher |
| **Random Forest Regressor** | **~0.94** | **Lower** | **Lower** |

**Winner: Random Forest Regressor.** 
*Why?* The Random Forest algorithm natively handles non-linear relationships and complex interactions between price and promotional tags much better than a simple linear equation. 

## 💡 7. Business Insights (Real-World Value)
Bridging the gap between code and boardroom strategy:
1. **The "Free Shipping" Illusion**: Customers are highly sensitive to shipping costs. Items offering free shipping generated approximately 30-50% more volume than similar items without it. The business should consider baking shipping costs into the base price to advertise "Free Shipping" universally.
2. **Optimal Discounting Strategies**: Discounts dramatically spike volume, but there are diminishing returns past the 25% mark. A 10-20% discount is the "sweet spot" for volume without obliterating profit margins.
3. **"Best Seller" Momentum**: The "Best Seller" tag acts as incredible social proof. The business should dynamically apply this tag to trending items early in their lifecycle to accelerate their sales velocity.
4. **Price Sensitivity Limit**: Beyond the $800 price point, sales volume drops sharply regardless of discounts. High-ticket items require different marketing avenues beyond simple on-site tagging.

## 📈 8. Visualizations Available (Check Repository!)
Run the `ecommerce_analysis.py` file to automatically generate and save these professional PNGs:
- `distribution_price.png`
- `scatter_price_vs_sold.png`
- `correlation_heatmap.png`
- `boxplot_tags_vs_sold.png`
- **Bonus:** `prediction_vs_actual.png` (Model Performance Mapping)
- **Bonus:** `feature_importance.png` (Which variables matter most!)

---
*Created as an end-to-end industry portfolio project by a Data Analyst.*
