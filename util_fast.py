import numpy as np
import math
import torch


def padRightDownCorner(img, stride, padValue):
    """仅保留必要的填充函数"""
    h = img.shape[0]
    w = img.shape[1]

    pad = 4 * [None]
    pad[0] = 0
    pad[1] = 0
    pad[2] = 0 if (h % stride == 0) else stride - (h % stride)
    pad[3] = 0 if (w % stride == 0) else stride - (w % stride)

    img_padded = img
    pad_up = np.tile(img_padded[0:1, :, :] * 0 + padValue, (pad[0], 1, 1))
    img_padded = np.concatenate((pad_up, img_padded), axis=0)
    pad_left = np.tile(img_padded[:, 0:1, :] * 0 + padValue, (1, pad[1], 1))
    img_padded = np.concatenate((pad_left, img_padded), axis=1)
    pad_down = np.tile(img_padded[-2:-1, :, :] * 0 + padValue, (pad[2], 1, 1))
    img_padded = np.concatenate((img_padded, pad_down), axis=0)
    pad_right = np.tile(img_padded[:, -2:-1, :] * 0 + padValue, (1, pad[3], 1))
    img_padded = np.concatenate((img_padded, pad_right), axis=1)

    return img_padded, pad


def transfer(model, model_weights):
    """模型权重转换"""
    transfered_model_weights = {}
    for weights_name in model.state_dict().keys():
        transfered_model_weights[weights_name] = model_weights['.'.join(weights_name.split('.')[1:])]
    return transfered_model_weights


def extract_body_keypoints(candidate, subset):
    """提取身体关键点坐标（无可视化）"""
    keypoints_data = []

    for person_idx, person in enumerate(subset):
        person_data = []
        for joint_idx in range(18):
            index = int(person[joint_idx])
            if index != -1 and index < len(candidate):
                x, y = candidate[index][0:2]
                score = candidate[index][2] if len(candidate[index]) > 2 else 0
                # 转换为Python标准类型
                person_data.append([float(x), float(y), float(score)])
            else:
                person_data.append([0.0, 0.0, 0.0])  # 未检测到的关节点

        # 检查是否至少有1个有效的关节点
        has_valid_points = any(score > 0.1 for _, _, score in person_data)
        if has_valid_points:
            keypoints_data.append(person_data)

    return keypoints_data


def extract_hand_keypoints(all_hand_peaks):
    """提取手部关键点坐标（无可视化）"""
    hand_data = []
    for hand_peaks in all_hand_peaks:
        hand_points = []
        for point in hand_peaks:
            x, y = point
            # 转换为Python标准类型
            hand_points.append([float(x), float(y)])
        hand_data.append(hand_points)
    return hand_data


def handDetect(candidate, subset, oriImg):
    """手部检测"""
    ratioWristElbow = 0.33
    detect_result = []
    image_height, image_width = oriImg.shape[0:2]

    for person in subset.astype(int):
        has_left = np.sum(person[[5, 6, 7]] == -1) == 0
        has_right = np.sum(person[[2, 3, 4]] == -1) == 0

        if not (has_left or has_right):
            continue

        hands = []
        if has_left:
            left_shoulder_index, left_elbow_index, left_wrist_index = person[[5, 6, 7]]
            x1, y1 = candidate[left_shoulder_index][:2]
            x2, y2 = candidate[left_elbow_index][:2]
            x3, y3 = candidate[left_wrist_index][:2]
            hands.append([x1, y1, x2, y2, x3, y3, True])

        if has_right:
            right_shoulder_index, right_elbow_index, right_wrist_index = person[[2, 3, 4]]
            x1, y1 = candidate[right_shoulder_index][:2]
            x2, y2 = candidate[right_elbow_index][:2]
            x3, y3 = candidate[right_wrist_index][:2]
            hands.append([x1, y1, x2, y2, x3, y3, False])

        for x1, y1, x2, y2, x3, y3, is_left in hands:
            x = x3 + ratioWristElbow * (x3 - x2)
            y = y3 + ratioWristElbow * (y3 - y2)
            distanceWristElbow = math.sqrt((x3 - x2) ** 2 + (y3 - y2) ** 2)
            distanceElbowShoulder = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            width = 1.5 * max(distanceWristElbow, 0.9 * distanceElbowShoulder)

            x -= width / 2
            y -= width / 2

            if x < 0: x = 0
            if y < 0: y = 0

            width1 = width
            width2 = width
            if x + width > image_width: width1 = image_width - x
            if y + width > image_height: width2 = image_height - y
            width = min(width1, width2)

            if width >= 20:
                detect_result.append([int(x), int(y), int(width), is_left])

    return detect_result


def npmax(array):
    """获取2D数组最大值索引"""
    arrayindex = array.argmax(1)
    arrayvalue = array.max(1)
    i = arrayvalue.argmax()
    j = arrayindex[i]
    return i, j