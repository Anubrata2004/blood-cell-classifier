import tensorflow as tf
import numpy as np
from medmnist import BloodMNIST

# Load model
model = tf.keras.models.load_model('blood_cell_classifier.keras')
print("Model loaded")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

# Load test data directly
test_dataset = BloodMNIST(split='test', download=True, size=28)

class_names = ["Basophil", "Eosinophil", "Erythroblast",
               "Immature Granulocyte", "Lymphocyte",
               "Monocyte", "Neutrophil", "Platelet"]

# Test first 20 images
print("\nTesting first 20 images:")
correct = 0
for i, (img, label) in enumerate(test_dataset):
    if i >= 20:
        break
    img_array = np.array(img).astype(np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    pred = model(img_array, training=False).numpy()
    pred_class = np.argmax(pred[0])
    true_class = int(np.array(label).flatten()[0])
    match = "✅" if pred_class == true_class else "❌"
    print(f"{match} True: {class_names[true_class]:25s} Pred: {class_names[pred_class]:25s} Conf: {pred[0][pred_class]*100:.1f}%")
    if pred_class == true_class:
        correct += 1

print(f"\nAccuracy on 20 samples: {correct}/20")