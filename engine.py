import random
import torchvision
import PIL
import torch


def rotate(imgs):
    num = imgs.shape[0]
    imgs_out_list = []
    angles = []

    for i in range(num):
        img = imgs[i, :, :, :]
        # 设置角度为 0/90/180/270
        angle = 90 * int(random.random() * 4)

        rotated_img = torchvision.transforms.functional.rotate(img, angle, PIL.Image.NEAREST, False, None)

        imgs_out_list.append(rotated_img)
        angles.append(angle)

    imgs_out = torch.stack(imgs_out_list)
    return imgs_out, angles


def flip(imgs):
    imgs_list = []
    flips = []
    for i in range(imgs.shape[0]):
        img = imgs[i, :, :, :]
        flipped_img = img

        flip_choice = int(random.random() * 4)
        if flip_choice == 0:
            pass

        if flip_choice == 1:
            flipped_img = torch.flip(flipped_img, [1])

        if flip_choice == 2:
            flipped_img = torch.flip(flipped_img, [2])

        if flip_choice == 3:
            flipped_img = torch.flip(flipped_img, [1, 2])

        flips.append(flip_choice)
        imgs_list.append(flipped_img)
    imgs_out = torch.stack(imgs_list)
    return imgs_out, flips


def rotate_back(outputs, angles):
    num = outputs.shape[0]
    outputs_out_list = []

    for i in range(num):
        output = outputs[i, :, :, :]
        angle = -angles[i]

        rotated_output = torchvision.transforms.functional.rotate(output, angle, PIL.Image.NEAREST, False, None)

        outputs_out_list.append(rotated_output)

    outputs_out = torch.stack(outputs_out_list)
    return outputs_out


def flip_back(outputs, flips):
    outs = []
    for i in range(outputs.shape[0]):
        output = outputs[i, :, :, :]
        flip_choice = flips[i]
        flipped_img = output

        if flip_choice == 0:
            pass

        if flip_choice == 1:
            flipped_img = torch.flip(flipped_img, [1])

        if flip_choice == 2:
            flipped_img = torch.flip(flipped_img, [2])

        if flip_choice == 3:
            flipped_img = torch.flip(flipped_img, [1, 2])

        outs.append(flipped_img)
    outs = torch.stack(outs)
    return outs
