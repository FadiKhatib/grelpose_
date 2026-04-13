import os


def returnCheckpointPath(expDirPath):
    if (not os.path.exists(expDirPath)):
        return None
    if (len(os.listdir(expDirPath)) == 0):
        return None
    checkPoint = sorted([int(num) for num in os.listdir(expDirPath)])[-1]  # the last checkpoint folder
    checkPointPath = expDirPath + "/" + str(checkPoint) + "/last.ckpt"
    if (os.path.isfile(checkPointPath)):
        return checkPointPath

    return None
