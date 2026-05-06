 Card Fraud Detection API



 Setup Instructions



1. Clone the repo

git clone <your-repo-url>

cd card\_fraud\_api



 2. Create virtual environment

python -m venv venv

venv\\Scripts\\activate



 3. Install dependencies

pip install -r requirements.txt



 4. Add the data

Place these files in the `data/` folder:

\- fraudTrain.csv

\- fraudTest.csv



Download from: https://www.kaggle.com/datasets/kartik2112/fraud-detection



 5. Train the model

python train.py



 6. Run the API

uvicorn api:app --reload

