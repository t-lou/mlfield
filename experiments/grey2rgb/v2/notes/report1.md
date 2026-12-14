## grey2rgb v2 first train session with result

### V1 as comparison

It was found out that the model got into plateau very soon and stopped to have meaning change in preview, except in the outdoor scene the model started to learn the blue sky at around 10k steps

As there were so many parameters to finetune in v2, the further investigation has stopped, perhaps color_bins fixes as well.

*grey2rgb_v1 step_0002000*

![v1](imgs/grey2rgb_v1/step_0002000.png)

*grey2rgb_v1 step_0010000*

![v1](imgs/grey2rgb_v1/step_0010000.png)

*grey2rgb_v1 step_0020000*

![v1](imgs/grey2rgb_v1/step_0020000.png)

### V2 without teacher

Without teacher, v2 results are almost identical as v1, it only learnt some meaningful color in outdoor scene on the sky, and it is slower than v1. The experiment was aborted.

*grey2rgb_v2 step_0002000*

![v1](imgs/grey2rgb_v2/step_0002000.png)

*grey2rgb_v2 step_0010000*

![v1](imgs/grey2rgb_v2/step_0010000.png)

*grey2rgb_v2 step_0014000*

![v1](imgs/grey2rgb_v2/step_0014000.png)


### V2 with teacher

With teacher, v2 results got much improved and started to have color at after 2000 steps, but in general the result looks like very old photo, which are orange and grey.

*grey2rgb_v2_dino step_0002000*

![v1](imgs/grey2rgb_v2_dino_base/step_0002000.png)

*grey2rgb_v2_dino step_0010000*

![v1](imgs/grey2rgb_v2_dino_base/step_0010000.png)

*grey2rgb_v2_dino step_0020000*

![v1](imgs/grey2rgb_v2_dino_base/step_0020000.png)

### V2 with teacher and color_bins

With teacher and color_bins, the colorization got much richer, but easily distorted, such as the strange blue color on clothes and rotten steak.

*grey2rgb_v2_dino_base step_0002000*

![v1](imgs/grey2rgb_v2_dino_colorbins/step_0002000.png)

*grey2rgb_v2_dino_base step_0010000*

![v1](imgs/grey2rgb_v2_dino_colorbins/step_0010000.png)

*grey2rgb_v2_dino_base step_0020000*

![v1](imgs/grey2rgb_v2_dino_colorbins/step_0020000.png)


### V2 with teacher and color_bins and more cropping

Similar as v2 with teacher and color_bins, but more cropping. Unfortunately the strange color is still there despite more colors.

*grey2rgb_v2_dino_colorbins_cropscalemin0.6 step_0002000*

![v1](imgs/grey2rgb_v2_dino_colorbins_cropscalemin0.6/step_0002000.png)

*grey2rgb_v2_dino_colorbins_cropscalemin0.6 step_0010000*

![v1](imgs/grey2rgb_v2_dino_colorbins_cropscalemin0.6/step_0010000.png)

*grey2rgb_v2_dino_colorbins_cropscalemin0.6 step_0020000*

![v1](imgs/grey2rgb_v2_dino_colorbins_cropscalemin0.6/step_0020000.png)
