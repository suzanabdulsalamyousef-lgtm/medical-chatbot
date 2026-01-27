# medical-chatbot 


# How to run?
# STEPS:
Clone the repository

git clonehttps://github.com/
# STEP 01- Create a conda environment after opening the repository
python -m venv medbot

medbot\Scripts\activate


# STEP 02- install the requirements
pip install -r requirements.txt

# run the following command to store embeddings to pinecone
python store_index.py
# Finally run the following command
python app.py
Now,

open up localhost: