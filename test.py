from models.networkfeature import SmallWorldfeature
from models.networkfeature import NodeFeatures
from models.networkfeature import CommunityStructure
from tools.load_data import load_dataset
import pandas as pd

df = pd.read_excel("C:/Users/35329/OneDrive/Desktop/SVRtest.xlsx", sheet_name="Sheet1", skiprows=2, index_col=0)

clustering,avg_path_length = SmallWorldfeature(df)
features = NodeFeatures(df)
communities = CommunityStructure(df)

print(clustering,avg_path_length)
print(features)
print(communities)