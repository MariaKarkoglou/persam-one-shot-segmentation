# One-Shot Personalized Object Segmentation Using PerSAM

This project implements and evaluates **PerSAM** (Personalized Segment Anything Model), a training-free method that turns Meta AI's Segment Anything Model (SAM) into a personalized object segmenter. From **one reference image** and its mask, the model learns what a specific object looks like and then finds and segments it automatically in new, unseen images. No retraining or fine-tuning is needed.

Developed for the **Computer Vision** course (MSc in Data Science & Information Technologies, National and Kapodistrian University of Athens, Fall 2025–2026).

**Author:** Maria Konstantina Karkoglou

## Repository contents

| Path | Description |
|------|-------------|
| `notebooks/Lab5_Karkoglou_Code.ipynb` | Full implementation and experiments (Google Colab) |
| `docs/Lab5_Karkoglou_Report.pdf` | Project report with methodology, dataset and results |
| `requirements.txt` | Python dependencies |

## How it works

The pipeline has three stages:

1. **Reference feature extraction (learning).** Four click points on the reference image prompt SAM to generate the object mask. SAM's image encoder produces a 256-channel, 64×64 feature map, and averaging the features inside the mask gives a single **256-dimensional prototype** of the object.
2. **Test image feature matching.** Each test image goes through the same encoder. Cosine similarity between the prototype and every spatial location produces a 64×64 **similarity heatmap**, and the **top-5** highest-scoring locations become the candidate object points.
3. **Automatic segmentation.** The five points are passed to SAM's mask decoder as foreground prompts, and the highest-confidence mask is kept.

```
Reference image → point prompts → SAM mask → masked feature averaging → prototype (256-d)
Test image → SAM features → similarity map → top-5 points → SAM decoder → final mask
```

## Dataset

A custom dataset of smartphone photos of a **teddy bear**. Each test image changes exactly one condition relative to the reference image, so the effect of each change can be measured on its own:

- **Lighting:** brighter and dimmer illumination
- **Background:** textured/patterned surface and a contrasting solid color
- **Clutter:** unrelated distractor objects, and other stuffed animals of similar style
- **Viewpoint / rotation:** different camera angles and horizontal object rotation
- **Scale**

An additional **generalization test** uses a coffee mug as the target, placed among 4–5 similar distractor mugs.

The images are stored on Google Drive (see the link in the report) and are not included in this repository.

## Results

- **Mean cosine similarity:** 0.853 (± 0.019); every test image was above the 0.7 detection threshold.
- **Mean mask coverage:** 0.313 (± 0.171).
- PerSAM handled changes in lighting, background, clutter and camera angle well.
- **Main failure mode: horizontal object rotation.** The object was still located with high similarity, but SAM produced an invalid mask for the two rotated images. Finding the object does not guarantee accurate boundaries.
- **Mug test:** one image was segmented perfectly; in the other two, the mask was incomplete or a distractor mug was segmented instead.

See the report for the full figures and discussion.

## Running the notebook

The notebook was developed in **Google Colab** with a **T4 GPU**.

1. Open `notebooks/Lab5_Karkoglou_Code.ipynb` in Colab and set the runtime to GPU.
2. Run the setup cells. They install the dependencies and download the SAM ViT-H checkpoint (`sam_vit_h_4b8939.pth`, ~2.5 GB).
3. Put your images in Google Drive and update the folder paths in the notebook to point to them:

   ```python
   DRIVE_REF_FOLDER    = '/content/drive/MyDrive/.../perSAM_reference'  # one reference image
   DRIVE_TEST_FOLDER   = '/content/drive/MyDrive/.../perSAM_test'       # test images
   DRIVE_OUTPUT_FOLDER = '/content/drive/MyDrive/.../perSAM_results'    # saved visualizations
   ```

4. Run the remaining cells. For each test image, the notebook shows the original image, the segmentation overlay and the similarity heatmap.

To run it locally instead, install the dependencies with `pip install -r requirements.txt` and replace the Google Drive cells with local folder paths.

## References

- Kirillov, A. et al. *Segment Anything.* arXiv:2304.02643, 2023.
- Zhang, R. et al. *Personalize Segment Anything Model with One Shot.* arXiv:2305.03048, 2023.
