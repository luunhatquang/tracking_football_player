from sklearn.cluster import KMeans
import numpy as np


class TeamAssigner:
    #Khai báo
    def __init__(self):
        self.team_colors = {}
        self.player_team_dict = {}
    
    #Khởi tạo mô hình KMeans phân thành 2 cụm màu
    def get_clustering_model(self, image):
        image_2d = image.reshape(-1, 3)
        kmeans = KMeans(n_clusters=2, 
                        init="k-means++", 
                        n_init=10, random_state=42).fit(image_2d)
        return kmeans
        
    #Lấy màu áo cầu thủ
    def get_player_color(self, frame, bbox):
        image = frame[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])]
        top_half_image = image[0: int(image.shape[0] / 2), :]
        
        #Chạy Kmeans để chia ra làm 2 cụm trong ảnh - 1 cụm nền 1 cụm màu áo
        kmeans = self.get_clustering_model(top_half_image)
        labels = kmeans.labels_
        
        #Tạo ảnh chứa nhãn cụm
        clustered_image = labels.reshape(top_half_image.shape[0], top_half_image.shape[1])
        
        #Tìm kiếm cụm nền trong 4 góc 
        corner_clusters = [clustered_image[0, 0], clustered_image[0, -1], clustered_image[-1, 0], clustered_image[-1, -1]]
        non_player_cluster = max(set(corner_clusters), key=corner_clusters.count)
        
        
        #Chọn cụm áo
        player_cluster = 1 - non_player_cluster
        
        
        #Lấy màu đại diện của áo
        player_color = kmeans.cluster_centers_[player_cluster]
        
        return player_color
        
        
    def assign_team_color(self, frame, player_detections):
        player_colors = []
        
        for _, player_detection in player_detections.items():
            bbox = player_detection["bbox"]
            player_color = self.get_player_color(frame, bbox)
            player_colors.append(player_color)
        
        #Phân thành 2 cụm tương ứng thành 2 đội dựa vào player_colors
        kmeans = KMeans(n_clusters=2, init="k-means++", n_init=1).fit(player_colors)   
        self.kmeans = kmeans
        self.team_colors[1] = kmeans.cluster_centers_[0]
        self.team_colors[2] = kmeans.cluster_centers_[1]
         
        
    def get_player_team(self, frame, player_bbox, player_id):
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]
        
        player_color = self.get_player_color(frame, player_bbox)

        # Dự đoán cụm của màu áo này
        team_id = int(self.kmeans.predict(player_color.reshape(1, -1))[0]) + 1
        
        self.player_team_dict[player_id] = team_id
        
        return team_id
            

        
        
            