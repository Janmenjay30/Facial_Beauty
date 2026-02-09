import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input

def create_rating_model(input_shape=(224, 224, 3)):
    """
    Creates a face rating model based on ResNet50.
    """
    # Base Model: ResNet50 pre-trained on ImageNet
    # include_top=False removes the final classification layers of ResNet50
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)

    # Freeze the base model layers so they aren't updated during initial training
    # (Optional, but recommended if you plan to train it continuously)
    base_model.trainable = False 

    # Add custom layers on top
    x = base_model.output
    
    # Global Average Pooling to reduce feature map
    x = GlobalAveragePooling2D()(x)
    
    # Dense Layer: A few fully connected layers
    x = Dense(1024, activation='relu')(x)
    x = Dense(512, activation='relu')(x)
    
    # Output Layer: Single neuron with Linear activation
    # Linear activation returns the direct weighted sum (good for regression/scores)
    prediction = Dense(1, activation='linear')(x)

    # Construct the full model
    model = Model(inputs=base_model.input, outputs=prediction)
    
    return model

def create_classification_model(input_shape=(224, 224, 3)):
    """
    Returns the standard ResNet50 model pre-trained on ImageNet for object classification.
    """
    # include_top=True keeps the final classification layers (1000 ImageNet classes)
    return ResNet50(weights='imagenet', include_top=True, input_shape=input_shape)

if __name__ == "__main__":
    model = create_rating_model()
    model.summary()
