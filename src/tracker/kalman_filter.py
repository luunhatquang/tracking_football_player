import numpy as np 

class BallKalman:
    def __init__ (self, x, y):
        self.x = np.array([[x],[y],[0],[0]], dtype = np.float32)
        
        self.F = np.array([
            [1, 0, 1, 0],
            [0, 1, 0 ,1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype = np.float32)
        
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype = np.float32)
        
        self.P = np.eye(4, dtype=np.float32) * 100.0
        
        self.Q = np.array([
            [10, 0, 0, 0],
            [0, 10, 0, 0],
            [0, 0, 25, 0],
            [0, 0, 0, 25],
        ], dtype=np.float32)
        
        self.R = np.eye(2, dtype=np.float32) * 50
        self.I = np.eye(4, dtype=np.float32)
        
    def _set_transition(self, dt: float) -> None:
        self.F[0, 2] = dt
        self.F[1, 3] = dt

    def predict(self, dt: float = 1.0):
        self._set_transition(dt)
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[0, 0], self.x[1, 0]
    
    def update(self, cx: float, cy: float, dt: float = 1.0):
        self._set_transition(dt)
        z = np.array([[cx], [cy]], dtype=np.float32)

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.P = (self.I - K @ self.H) @ self.P

        return self.x[0, 0], self.x[1, 0]
    
    def velocity(self):
        return self.x[2, 0], self.x[3, 0]


    def select_best_ball_detection(detections, pred_x, pred_y, max_distance=50.0):
        """Return the closest valid ball detection near the predicted position."""
        best_det = None
        best_dist = float("inf")

        for det in detections:
            x1, y1, x2, y2, conf = det
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            dist = np.hypot(cx - pred_x, cy - pred_y)
            if dist < best_dist:
                best_dist = dist
                best_det = det

        if best_det is not None and best_dist < max_distance:
            x1, y1, x2, y2, conf = best_det
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            return best_det, cx, cy

        return None, None, None