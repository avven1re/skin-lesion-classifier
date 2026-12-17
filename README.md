# Title


## Problem Description


## Dataset
The dataset in use is [*DermaMNIST-C*](https://zenodo.org/records/12739457) (Abhishek et al., 2024), which is the correction of the original DermaMNIST dataset (Yang et al., 2023) from HAM10000 (Tschandl et al., 2018). The split sizes of DermaMNIST (from HAM10000) are 7007/1003/2005 of train/val/test splits. This dataset was found to have data leakage issue (Abhishek et al., 2025)– the same lesion appeared in several splits (e.g. 641 lesions shared between train and test). Therefore, Abhishek et al. moved those images to train, giving 8215/573/1227, and this corrected version is used in this project.

In this project, you can run the following code to download the dataset from the project root:
```bash
uv run python src/skinlesion/download_data.py
```

the two files, `DermaMNIST-C.csv` and  `dermamnist_corrected_224.npz`, will be stored in `data/` folder.
- `DermaMNIST-C.csv`: metadata, including the demographic information of the patients, the 7 lesion classes of interest (the target variable in this project), and the 3 split types.
- `dermamnist_corrected_224.npz`: Including images data and labels (7 classes of interest) of the three splits (train, val, and test).
To see more, please check `notebook/notebook.ipynb`.
## EDA
The class distribution of the data:

| **class** | test | train | val |
| --------- | ---- | ----- | --- |
| akiec     | 35   | 273   | 19  |
| bcc       | 44   | 448   | 22  |
| bkl       | 105  | 944   | 50  |
| df        | 8    | 102   | 5   |
| mel       | 70   | 1021  | 22  |
| nv        | 948  | 5309  | 448 |
| vasc      | 17   | 118   | 7   |

Although this dataset corrects the data leakage issue from the original dataset, the class imbalance is still a concern. Class proportions differ between train and test (e.g. `mel` ~12% in train vs ~6% in test), a side effect of how DermaMNIST-C was built. Therefore, the macro F1, pre–class recall, and weighted loss are used. 

The image size is 224x224x3, where 3 represent the channels (RGB).

Here is a sample image:

![](/pics/image.png)

In the preprocess part, several data augmentations are used: Random horizontal / vertical flips, and random rotation:

![](/pics/grids.png)

The corners after rotation are filled with black color.

## Modeling

## Results

## Project Structure

## How to run

## Deployment

## Limitations and Future work

## References
Abhishek, K., Jain, A., & Hamarneh, G. (2024). Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets (Version v1.1) [Dataset]. Zenodo. [https://doi.org/10.5281/zenodo.12739457](https://doi.org/10.5281/zenodo.12739457)

Abhishek, K., Jain, A. & Hamarneh, G. Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets. _Sci Data_ **12**, 196 (2025). https://doi.org/10.1038/s41597-025-04382-5

Tschandl, Rosendahl & Kittler, "The HAM10000 dataset…", _Scientific Data_ (2018), DOI 10.1038/sdata.2018.161, also hosted on Harvard Dataverse (doi:10.7910/DVN/DBW86T)

Yang et al., _Scientific Data_ (2023), DOI 10.1038/s41597-022-01721-8 [Dataset].[https://medmnist.com](https://medmnist.com)

## License

- **Code**: MIT License, see [LICENSE](LICENSE).
- **Data**: DermaMNIST-C images (`.npz`) are licensed under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/);
  the metadata CSV under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The data is not included in this repository; see [Dataset](#dataset).
- **Trained model**: trained on CC BY-NC 4.0 data and intended for
  non-commercial, educational use only. Not for clinical use.