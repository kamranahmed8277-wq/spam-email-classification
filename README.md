# 📧 Spam Email Classification

Machine Learning project to classify emails as **SPAM** or **NOT SPAM** using Python.

---

## 🚀 Features
- Classifies emails as **SPAM** or **NOT SPAM**  
- Uses **TF-IDF** for text feature extraction  
- Uses **Logistic Regression** for model training  
- Provides accuracy metrics on training and test data  
- Predicts real-time emails  

---

## 🛠️ Tech Stack
- Python  
- NumPy & Pandas for data manipulation  
- Scikit-learn for ML & text vectorization  
- PyCharm for development  

---

## 📂 Project Structure

```text
spam-email-classification/
│── data/
│   └── mail_data.csv        # Dataset with labeled emails
│── src/
│   └── model.py             # ML model and prediction functions
│── main.py                  # Runs model training & testing
│── requirements.txt         # Python dependencies
│── README.md                # Project explanation
│── .gitignore               # Ignore unnecessary files


📊 Dataset Source
CSV file: mail_data.csv

Columns:
Message → Email text
Category → Label (spam=0, ham=1)

▶️ How to Run
Clone the repository:
git clone https://github.com/kamranahmed8277-wq/spam-email-classification.git

1. Install dependencies:
    pip install -r requirements.txt

2.Run the project:
     python main.py

3.Test with your own email text inside main.py.

📊 Sample Output

Model Accuracy: 0.97
Email: Hey, are we meeting tomorrow?
Prediction: SPAM: 3.15% | NOT SPAM: 96.85%

🔥 Next Steps / Enhancements
Deploy as web app using Streamlit
Add model saving & loading with Pickle
Include confusion matrix & ROC curve visualization
Expand dataset for better accuracy

👨‍💻 Author

Kamran Ahmed
Aspiring AI/ML Engineer | Python | NLP | Machine Learning
