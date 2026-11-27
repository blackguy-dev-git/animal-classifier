
import os
from PIL import Image
from torchvision import transforms

path = r"H:\resume_projects\image_classifier\animal-classifier\data-set\archive\raw-img"

categories = os.listdir(path)

transform = transforms.Resize((128, 128))
tensor_transform = transforms.ToTensor()

for category in categories:
    category_path = os.path.join(path, category)
    images = os.listdir(category_path)

    for image_name in images[:1]:
        image_path = os.path.join(category_path, image_name)

        try:
            img = Image.open(image_path).convert("RGB")

            print("Category:", category)
            print("Format:", img.format)
            print("Dimensions:", img.size)

            resized_img = transform(img)
            img_tensor = tensor_transform(resized_img)

            print("Tensor shape:", img_tensor.shape)
            print("Tensor dtype:", img_tensor.dtype)
            print("Pixel range:", img_tensor.min().item(),
                  img_tensor.max().item())
            print("--------------------")

        except Exception as e:
            print("Could not open:", image_name, e)
