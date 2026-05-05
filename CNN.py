import torch

import numpy as np
import torchvision.transforms as T
from wildlife_tools.data.dataset import WildlifeDataset


from itertools import chain

import pandas as pd
import timm
from torch.optim import SGD

from wildlife_tools.train import ArcFaceLoss, BasicTrainer

if __name__ == "__main__":
    # Dataset configuration
    metadata = pd.read_csv(r"C:\Users\mmmgg\Documents\university\06 semester\Software Engineering\HW\HW 6\metadata\datasets\SeaTurtleIDHeads\metadata.csv")
    image_root = r"C:\Users\mmmgg\Documents\university\06 semester\Software Engineering\HW\HW 6\data\256x256_bbox"
    transform = T.Compose(
        [
            T.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0)),
            #T.RandAugment(num_ops=2, magnitude=20),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    dataset = WildlifeDataset(metadata=metadata.query('split == "train"'), root=image_root, transform=transform)
    dataset_test = WildlifeDataset(
    metadata=metadata.query('split == "test"'), 
    root=image_root, 
    transform=transform
    )

    from wildlife_tools.features import DeepFeatures
    from wildlife_tools.similarity import CosineSimilarity
    from wildlife_tools.inference import KnnClassifier
    
    
    # 1. Load the pre-trained MegaDescriptor (Tiny version for speed)
    # This is the "brain" the researchers already trained for you!
    name = 'hf-hub:BVRA/MegaDescriptor-T-224'
    backbone = timm.create_model(name, num_classes=0, pretrained=True)
    extractor = DeepFeatures(backbone, device="cuda")
    
    # 2. Skip training and go straight to feature extraction
    features_train = extractor(dataset)       # Known turtles
    features_test = extractor(dataset_test)    # Mystery turtles 

    # 3. Calculate Similarity
    # This creates the 'similarity' matrix (comparing every test turtle to every training turtle)
    similarity_func = CosineSimilarity()
    similarity = similarity_func(features_test, features_train)['cosine']
    
    pd.DataFrame.fillna_original = pd.DataFrame.fillna
    def fillna_patched(self, value=None, method=None, **kwargs):
        if method == "ffill":
            return self.ffill(**kwargs)
        return self.fillna_original(value=value, **kwargs)
    
    pd.DataFrame.fillna = fillna_patched

    # 4. Create the Classifier
    # database_labels are the identities of the turtles in your training set
    classifier = KnnClassifier(database_labels=dataset.labels_string, k=1)

    # 5. Get Predictions and Calculate Accuracy
    predictions = classifier(similarity)

    # Compare predictions to the actual labels in the test set
    accuracy = np.mean(predictions == dataset_test.labels_string)
    print(f"Final Project Accuracy: {accuracy * 100:.2f}%")
    
    torch.save(backbone.state_dict(), "turtle_backbone_v1.pth")
    print("Model saved successfully!")
