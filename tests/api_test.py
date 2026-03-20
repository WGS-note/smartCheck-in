import requests


def test_detect_endpoint(url):

    payload = {
        # "person_ids": "LXTEST01",
        "person_ids": "LXTEST01,LXTEST02",
        "save_vis": "true"
    }

    files = [
        # ('image_file', ('test_image.jpg', open(f'{root_path}/企业微信截图_17719271155508.png', 'rb'), 'image/jpg'))
        # ('image_file', ('test_image.jpg', open(f'{root_path}/企业微信截图_17719271557044.png', 'rb'), 'image/jpg'))
        # ('image_file', ('test_image.jpg', open(f'{root_path}/企业微信截图_17719271988547.png', 'rb'), 'image/png'))
        # ('image_file', ('test_image.jpg', open(f'{root_path}/20260202110549.jpg', 'rb'), 'image/png'))
        # ('image_file', ('test_image.jpg', open(f'{root_path}/20260213143846.jpg', 'rb'), 'image/png'))
        # ('image_file', ('test_image.jpg', open(f'{root_path}/20260213145716.jpg', 'rb'), 'image/png'))
        # ('image_file', ('test_image.jpg', open(f'{root_path}/20260213144500.jpg', 'rb'), 'image/png')),
        # ('image_file', ('test_image.jpg', open(f'{root_path}/20260213144232.jpg', 'rb'), 'image/png'))

        # ('image_file', ('1_10.jpg', open(f'/home/wangguisen/projects/smartCheck-in/data/same_face/person_1/1_10.jpg', 'rb'), 'image/jpg'))
        ('image_file', ('1_11.jpg', open(f'/home/wangguisen/projects/smartCheck-in/data/same_face/person_1/1_11.jpg', 'rb'), 'image/jpg'))
        # ('image_file', ('same_p1_p2.png', open(f'/home/wangguisen/projects/smartCheck-in/assets/same_p1_p2.png', 'rb'), 'image/png'))

        # ('image_file', ('test_image.jpg', open(f'{root_path}/err.png', 'rb'), 'image/png'))
        # ('image_file', ('test_image.jpg', open(f'/home/wangguisen/projects/smartCheck-in/assets/20260123130004.jpg', 'rb'), 'image/jpg'))
    ]

    response = requests.post(url, data=payload, files=files)

    print("[INFO] response.status_code: ", response.status_code)
    print("[INFO] response: ", response.json())



def test_init_endpoint(url):

    payload = {
        "person_id": "LXTEST01",
        "person_name": "测试",
    }

    files = [
        # ('image_files', ('2per.jpg', open("/home/wangguisen/projects/smartCheck-in/assets/20260213144500.jpg", 'rb'), 'image/jpg')),

        # ('image_files', ('origin.jpg', open("/home/wangguisen/projects/smartCheck-in/data/same_face/person_1/origin.jpg", 'rb'), 'image/jpg')),
        # ('image_files', ('1_1.jpg', open("/home/wangguisen/projects/smartCheck-in/data/same_face/person_1/1_1.jpg", 'rb'), 'image/jpg')),
        # ('image_files', ('1_2.jpg', open("/home/wangguisen/projects/smartCheck-in/data/same_face/person_1/1_2.jpg", 'rb'), 'image/jpg')),

        # # ('image_files', ('not_same.jpg', open("/home/wangguisen/projects/smartCheck-in/assets/20260213145716.jpg", 'rb'), 'image/jpg')),

        # ('image_files', ('1_8.jpg', open("/home/wangguisen/projects/smartCheck-in/data/same_face/person_1/1_8.jpg", 'rb'), 'image/jpg')),
        # ('image_files', ('1_9.jpg', open("/home/wangguisen/projects/smartCheck-in/data/same_face/person_1/1_9.jpg", 'rb'), 'image/jpg')),
        ('image_files', ('1_14.jpg', open("/home/wangguisen/projects/smartCheck-in/data/same_face/person_1/1_14.jpg", 'rb'), 'image/jpg')),
    ]

    response = requests.post(url, data=payload, files=files)

    print("[INFO] response.status_code: ", response.status_code)
    print("[INFO] response: ", response.json())



if __name__ == '__main__':
    """
    python -m tests.api_test
    """

    # root_path = "/root/autodl-tmp/smartCheck-in/assets"
    # url = "http://127.0.0.1:6006/smartCheck-In/detect"

    # test_init_endpoint(init_url)

    # test_detect_endpoint(detect_url)

