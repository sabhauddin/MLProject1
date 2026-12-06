# Read comment at last for more clarity

import os
import sys 
from src.exception import CustomException
from src.logger import logging
import pandas as pd 
from sklearn.model_selection import train_test_split
from dataclasses import dataclass

from src.components.data_transformation import DataTransformation
from src.components.data_transformation import DataTransformationConfig

from src.components.model_trainer import ModelTrainerConfig
from src.components.model_trainer import ModelTrainer

@dataclass 
class DataIngestionConfig:
    train_data_path:str=os.path.join('artifacts', "train.csv")
    test_data_path:str=os.path.join('artifacts',"test.csv")
    raw_data_path:str=os.path.join('artifacts',"data.csv")


class DataIngestion:
    def __init__(self):
        self.ingestion_config=DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method or component")
        try:
            df=pd.read_csv('notebook/data/stud.csv')
            logging.info('Read the dataset as dataframe')

            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path),exist_ok=True)
            df.to_csv(self.ingestion_config.raw_data_path,index=False, header=True)

            logging.info("Train test split initiated")
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)
            train_set.to_csv(self.ingestion_config.train_data_path, index=False,header=True)
            test_set.to_csv(self.ingestion_config.test_data_path,index=False,header=True)

            logging.info("Ingestion of the data is completed")

            return(
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            raise CustomException(e, sys)

if __name__=="__main__":
    obj=DataIngestion()
    train_data,test_data=obj.initiate_data_ingestion()

    data_transformation=DataTransformation()
    train_arr,test_arr,_=data_transformation.initiate_data_transformation(train_data,test_data)

    modeltrainer=ModelTrainer()
    print(modeltrainer.initiate_model_trainer(train_arr,test_arr))






















# This snippet defines a configuration class in Python—a common pattern in end-to-end machine learning projects used to store file paths and settings in one clean, organized place.
# Here is a line-by-line breakdown of every piece of syntax and why it is written this way.

# 1. @dataclass (Decorator)

# • What it is: A built-in Python decorator from the dataclasses module (from dataclasses import dataclass).
# • What it does: When you put @dataclass above a class, Python automatically writes boilerplate methods for you behind the scenes—most importantly __init__() (the constructor), __repr__() (clean printing), and __eq__() (comparing two objects).
# • Why use it: Normally, to store variables in a class, you have to write def __init__(self, ...): self.x = x. With @dataclass, you just list the variable names and types, saving time and keeping configuration classes clean.

# 2. class DataIngestionConfig:

# • What it is: A class definition named DataIngestionConfig.
# • What it does: It acts as a blueprint/container specifically for the Data Ingestion step of an ML pipeline (the stage where raw data is loaded, split into train/test sets, and saved).
# • Why use it: Instead of hardcoding file paths inside your functions, you group all paths needed for data ingestion into one object so they are easy to pass around and maintain.

# 3. train_data_path: str = ... (Type Hint + Default Value)

# • train_data_path: The attribute (variable) name inside the class.
# • : str: A type hint. In a @dataclass, type hints are required so Python knows which attributes belong to the dataclass. It tells other developers (and your code editor) that this variable holds a text string (str).
# • = ...: Sets a default value. When you create an instance (config = DataIngestionConfig()), config.train_data_path automatically gets this path without you needing to pass any arguments.

# 4. os.path.join('artifacts', "train.csv")

# • What it is: A function from Python's built-in os module (import os).
# • What it does: It safely combines folder names and file names into a valid file path for whatever operating system your code runs on:
# 	• On Windows, it outputs: 'artifacts\\train.csv'
# 	• On Linux / macOS, it outputs: 'artifacts/train.csv'
# • Why use it: Writing 'artifacts/train.csv' manually can break on Windows or cause slash-direction bugs. os.path.join() guarantees your ML project runs smoothly across different machines and cloud servers.

# How It Looks in Practice

# Here is how this class is typically used inside a real ML pipeline:
# python
# import os
# from dataclasses import dataclass

# @dataclass
# class DataIngestionConfig:
#     train_data_path: str = os.path.join("artifacts", "train.csv")
#     test_data_path: str = os.path.join("artifacts", "test.csv")
#     raw_data_path: str = os.path.join("artifacts", "data.csv")

# # Create an instance of the config
# config = DataIngestionConfig()

# print(config)
# # Output: DataIngestionConfig(train_data_path='artifacts/train.csv', test_data_path='artifacts/test.csv', raw_data_path='artifacts/data.csv')

# print(config.train_data_path)
# # Output: artifacts/train.csv (or artifacts\train.csv on Windows)



# logging.info("xxbxbbx") writes an informational log message ("xxbxbbx") using Python's built-in logging module, which is the standard replacement for print() in production Python and machine learning projects.

# How It Works

# • logging: Python's built-in module for tracking events that happen while your code runs.
# • .info(...): Records a message at the INFO severity level—used to confirm that normal steps in your program are working as expected (for example, "Data ingestion started" or "Train-test split completed").
# • "xxbxbbx": The placeholder message string being recorded.

# Why Use logging.info() Instead of print()?


# Feature	print()	logging.info()
# Output destination	Only prints to the console/terminal	Can save directly to .log files, consoles, or cloud monitors
# Metadata	Shows only your message	Automatically adds timestamps, file names, line numbers, and severity levels
# Filtering	Must manually delete or comment out	Can turn levels on/off globally (e.g., hide DEBUG/INFO in production)


# Typical Setup in an ML Project
