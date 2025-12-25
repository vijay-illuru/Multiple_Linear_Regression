# Housing Price Prediction using Multiple Linear Regression

This project implements a Multiple Linear Regression model to predict house prices using a real-world housing dataset. The model learns the relationship between multiple house features and the target price.

---

## 📌 Dataset
The dataset contains both numerical and categorical features related to houses, such as:
- Area
- Bedrooms
- Bathrooms
- Stories
- Parking
- Main road access
- Guest room
- Basement
- Hot water heating
- Air conditioning
- Preferred area
- Furnishing status

Target variable:
- Price

---

## 🧠 Concepts Covered
- Feature vs Label
- Handling categorical variables (encoding)
- Train–Test Split
- Multiple Linear Regression
- Model evaluation using MSE, RMSE, and R² score

---

## 🔄 Workflow
1. Load the housing dataset
2. Encode categorical variables (yes/no and furnishing status)
3. Separate features (X) and label (y)
4. Split data into training and testing sets
5. Train Multiple Linear Regression model
6. Make predictions on unseen data
7. Evaluate model performance

---

## 📊 Model Evaluation
- **RMSE**: Measures average prediction error in actual price units
- **R² Score**: Measures how well the model explains variance in house prices

The model achieved an R² score of approximately **0.65**, making it a solid baseline regression model.

---

## 🛠 Technologies Used
- Python
- NumPy
- Pandas
- Scikit-learn

---

## 📁 Project Structure
