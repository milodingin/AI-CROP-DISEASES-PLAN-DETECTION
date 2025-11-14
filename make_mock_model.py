import h5py
import numpy as np

# Create a simple HDF5 file that mimics a Keras model weights file
with h5py.File('model.h5', 'w') as f:
    # Create dummy weight groups for the model architecture
    # This is a minimal mock that won't crash on load
    
    # Add some dummy data that won't cause errors
    f.create_dataset('model_weights', data=np.random.randn(1, 1))
    f.attrs['model_config'] = '{"class_name": "Model"}'

print("Mock model.h5 created successfully")
