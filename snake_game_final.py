import pygame
import random
import cv2
import numpy as np
from collections import deque
import math

# Try to import mediapipe, fallback to simple detection
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("MediaPipe not available, using basic detection")

# Initialize Pygame
pygame.init()

# Game Constants
WINDOW_WIDTH = 900
WINDOW_HEIGHT = 700
GRID_SIZE = 30
GRID_WIDTH = WINDOW_WIDTH // GRID_SIZE
GRID_HEIGHT = WINDOW_HEIGHT // GRID_SIZE

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
DARK_GRAY = (40, 40, 40)
LIGHT_GRAY = (60, 60, 60)
SNAKE_GREEN = (50, 255, 50)
SNAKE_LIGHT = (100, 255, 100)
SNAKE_DARK = (30, 200, 30)
RED = (255, 50, 50)
DARK_RED = (200, 0, 0)
YELLOW = (255, 215, 0)
BLUE = (70, 130, 180)
GRID_LINE = (30, 30, 30)

# Directions
UP = (0, -1)
DOWN = (0, 1)
LEFT = (-1, 0)
RIGHT = (1, 0)

class MediaPipeGestureDetector:
    """Best hand detection using MediaPipe"""
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.direction_buffer = deque(maxlen=5)
        self.current_direction = None
        
    def detect_gesture(self, frame):
        """Detect hand gesture using MediaPipe landmarks"""
        height, width = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        
        # Draw center reference
        center_x, center_y = width // 2, height // 2
        cv2.circle(frame, (center_x, center_y), 10, (100, 100, 100), -1)
        cv2.circle(frame, (center_x, center_y), 15, (200, 200, 200), 2)
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Draw hand landmarks
            self.mp_draw.draw_landmarks(
                frame, 
                hand_landmarks, 
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                self.mp_draw.DrawingSpec(color=(0, 255, 255), thickness=2)
            )
            
            # Get wrist position (landmark 0)
            wrist = hand_landmarks.landmark[0]
            wrist_x = int(wrist.x * width)
            wrist_y = int(wrist.y * height)
            
            # Get middle finger tip (landmark 12)
            middle_tip = hand_landmarks.landmark[12]
            tip_x = int(middle_tip.x * width)
            tip_y = int(middle_tip.y * height)
            
            # Draw line from wrist to finger tip
            cv2.line(frame, (wrist_x, wrist_y), (tip_x, tip_y), (255, 0, 255), 3)
            cv2.circle(frame, (tip_x, tip_y), 10, (255, 255, 0), -1)
            
            # Calculate direction vector
            dx = tip_x - wrist_x
            dy = tip_y - wrist_y
            
            # Determine gesture based on angle
            angle = math.atan2(dy, dx)
            angle_deg = math.degrees(angle)
            
            # Convert angle to direction
            detected_dir = None
            if -45 <= angle_deg < 45:
                detected_dir = RIGHT
                dir_text = "RIGHT"
            elif 45 <= angle_deg < 135:
                detected_dir = DOWN
                dir_text = "DOWN"
            elif angle_deg >= 135 or angle_deg < -135:
                detected_dir = LEFT
                dir_text = "LEFT"
            else:
                detected_dir = UP
                dir_text = "UP"
            
            # Add to buffer
            if detected_dir:
                self.direction_buffer.append(detected_dir)
            
            # Display direction
            cv2.putText(frame, dir_text, (50, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
            
            # Show instruction
            cv2.putText(frame, "Point your hand in direction", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Return most common direction
            if len(self.direction_buffer) >= 3:
                return max(set(self.direction_buffer), key=self.direction_buffer.count)
        else:
            cv2.putText(frame, "Show your hand!", (width // 2 - 100, height // 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return None

class SimpleGestureDetector:
    """Fallback simple detection"""
    def __init__(self):
        self.hand_positions = deque(maxlen=15)
        self.current_direction = None
        
    def detect_gesture(self, frame):
        height, width = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Skin detection
        lower_skin = np.array([0, 30, 60], dtype=np.uint8)
        upper_skin = np.array([20, 150, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 5000:
                M = cv2.moments(largest)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    
                    cv2.drawContours(frame, [largest], 0, (0, 255, 0), 2)
                    cv2.circle(frame, (cx, cy), 15, (0, 255, 255), -1)
                    
                    self.hand_positions.append((cx, cy))
                    
                    if len(self.hand_positions) >= 10:
                        old_x, old_y = self.hand_positions[-10]
                        dx = cx - old_x
                        dy = cy - old_y
                        
                        if abs(dx) > 20 or abs(dy) > 20:
                            if abs(dx) > abs(dy):
                                self.current_direction = RIGHT if dx > 0 else LEFT
                            else:
                                self.current_direction = DOWN if dy > 0 else UP
                            
                            dir_text = {UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT"}
                            if self.current_direction in dir_text:
                                cv2.putText(frame, dir_text[self.current_direction], (50, 80),
                                           cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
                    
                    return self.current_direction
        
        cv2.putText(frame, "Show your hand", (width // 2 - 100, height // 2),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return None

class Snake:
    def __init__(self):
        self.reset()
        
    def reset(self):
        start_x = GRID_WIDTH // 2
        start_y = GRID_HEIGHT // 2
        self.body = [(start_x, start_y), (start_x - 1, start_y), (start_x - 2, start_y)]
        self.direction = RIGHT
        self.grow = False
        
    def move(self):
        head_x, head_y = self.body[0]
        new_head = (head_x + self.direction[0], head_y + self.direction[1])
        
        self.body.insert(0, new_head)
        if not self.grow:
            self.body.pop()
        else:
            self.grow = False
            
    def change_direction(self, new_direction):
        if (self.direction[0] * -1, self.direction[1] * -1) != new_direction:
            self.direction = new_direction
            
    def check_collision(self):
        head_x, head_y = self.body[0]
        
        if head_x < 0 or head_x >= GRID_WIDTH or head_y < 0 or head_y >= GRID_HEIGHT:
            return True
            
        if self.body[0] in self.body[1:]:
            return True
            
        return False
        
    def eat_food(self, food_pos):
        if self.body[0] == food_pos:
            self.grow = True
            return True
        return False
    
    def draw(self, screen):
        """Draw snake with glow effect"""
        for i, (x, y) in enumerate(self.body):
            px = x * GRID_SIZE
            py = y * GRID_SIZE
            
            if i == 0:  # Head
                # Glow effect
                glow_surface = pygame.Surface((GRID_SIZE + 20, GRID_SIZE + 20), pygame.SRCALPHA)
                pygame.draw.circle(glow_surface, (*SNAKE_GREEN, 30), 
                                 (GRID_SIZE // 2 + 10, GRID_SIZE // 2 + 10), GRID_SIZE)
                screen.blit(glow_surface, (px - 10, py - 10))
                
                # Head
                pygame.draw.rect(screen, SNAKE_LIGHT, (px + 2, py + 2, GRID_SIZE - 4, GRID_SIZE - 4), border_radius=12)
                
                # Eyes
                if self.direction == RIGHT:
                    eye1, eye2 = (px + 20, py + 8), (px + 20, py + 20)
                elif self.direction == LEFT:
                    eye1, eye2 = (px + 8, py + 8), (px + 8, py + 20)
                elif self.direction == UP:
                    eye1, eye2 = (px + 8, py + 8), (px + 20, py + 8)
                else:
                    eye1, eye2 = (px + 8, py + 20), (px + 20, py + 20)
                
                pygame.draw.circle(screen, WHITE, eye1, 5)
                pygame.draw.circle(screen, WHITE, eye2, 5)
                pygame.draw.circle(screen, BLACK, eye1, 3)
                pygame.draw.circle(screen, BLACK, eye2, 3)
                
            else:  # Body
                brightness = 1 - (i / len(self.body)) * 0.4
                color = tuple(int(c * brightness) for c in SNAKE_GREEN)
                pygame.draw.rect(screen, color, (px + 4, py + 4, GRID_SIZE - 8, GRID_SIZE - 8), border_radius=8)
                pygame.draw.circle(screen, SNAKE_LIGHT, (px + 10, py + 10), 3)

class Food:
    def __init__(self):
        self.position = self.generate_position()
        self.animation = 0
        
    def generate_position(self):
        return (random.randint(0, GRID_WIDTH - 1), random.randint(0, GRID_HEIGHT - 1))
        
    def respawn(self, snake_body):
        while True:
            self.position = self.generate_position()
            if self.position not in snake_body:
                break
        self.animation = 0
    
    def draw(self, screen):
        """Draw animated apple"""
        x, y = self.position
        px = x * GRID_SIZE + GRID_SIZE // 2
        py = y * GRID_SIZE + GRID_SIZE // 2
        
        self.animation += 0.1
        pulse = math.sin(self.animation) * 2
        radius = GRID_SIZE // 2 - 4 + pulse
        
        # Glow
        glow_surface = pygame.Surface((GRID_SIZE + 20, GRID_SIZE + 20), pygame.SRCALPHA)
        pygame.draw.circle(glow_surface, (*RED, 40), (GRID_SIZE // 2 + 10, GRID_SIZE // 2 + 10), int(radius + 10))
        screen.blit(glow_surface, (px - GRID_SIZE // 2 - 10, py - GRID_SIZE // 2 - 10))
        
        # Apple
        pygame.draw.circle(screen, RED, (px, py), int(radius))
        pygame.draw.circle(screen, DARK_RED, (px, py), int(radius), 2)
        pygame.draw.circle(screen, (255, 150, 150), (px - 5, py - 5), int(radius // 3))
        
        # Stem
        pygame.draw.line(screen, (101, 67, 33), (px, py - int(radius)), (px, py - int(radius) - 5), 3)
        
        # Leaf
        leaf = [(px, py - int(radius) - 5), (px + 6, py - int(radius) - 8), (px + 3, py - int(radius) - 3)]
        pygame.draw.polygon(screen, SNAKE_DARK, leaf)

class SnakeGame:
    def __init__(self):
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Snake Game - Advanced Hand Control")
        self.clock = pygame.time.Clock()
        self.font_large = pygame.font.Font(None, 48)
        self.font_medium = pygame.font.Font(None, 36)
        self.font_small = pygame.font.Font(None, 24)
        
        self.snake = Snake()
        self.food = Food()
        self.score = 0
        self.high_score = 0
        self.game_over = False
        self.particles = []
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Warning: Camera not available. Use arrow keys.")
            self.camera_available = False
        else:
            self.camera_available = True
            if MEDIAPIPE_AVAILABLE:
                self.gesture_detector = MediaPipeGestureDetector()
                print("Using MediaPipe hand detection (best quality)")
            else:
                self.gesture_detector = SimpleGestureDetector()
                print("Using simple hand detection")
        
    def create_particles(self, x, y):
        for _ in range(20):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(2, 8)
            self.particles.append({
                'x': x * GRID_SIZE + GRID_SIZE // 2,
                'y': y * GRID_SIZE + GRID_SIZE // 2,
                'vx': math.cos(angle) * speed,
                'vy': math.sin(angle) * speed,
                'life': 40,
                'color': random.choice([RED, YELLOW, (255, 100, 100), (255, 200, 0)])
            })
    
    def update_particles(self):
        for particle in self.particles[:]:
            particle['x'] += particle['vx']
            particle['y'] += particle['vy']
            particle['vy'] += 0.2  # Gravity
            particle['life'] -= 1
            
            if particle['life'] <= 0:
                self.particles.remove(particle)
            else:
                alpha = particle['life'] / 40
                size = int(8 * alpha)
                if size > 0:
                    pygame.draw.circle(self.screen, particle['color'], 
                                     (int(particle['x']), int(particle['y'])), size)
        
    def draw_background(self):
        self.screen.fill(BLACK)
        for row in range(GRID_HEIGHT + 1):
            pygame.draw.line(self.screen, GRID_LINE, (0, row * GRID_SIZE), (WINDOW_WIDTH, row * GRID_SIZE), 1)
        for col in range(GRID_WIDTH + 1):
            pygame.draw.line(self.screen, GRID_LINE, (col * GRID_SIZE, 0), (col * GRID_SIZE, WINDOW_HEIGHT), 1)
    
    def draw_ui(self):
        # Score panel
        panel = pygame.Rect(10, 10, 300, 80)
        pygame.draw.rect(self.screen, (20, 20, 20), panel, border_radius=10)
        pygame.draw.rect(self.screen, YELLOW, panel, 3, border_radius=10)
        
        score_text = self.font_medium.render(f"Score: {self.score}", True, WHITE)
        high_text = self.font_small.render(f"High: {self.high_score}", True, YELLOW)
        self.screen.blit(score_text, (20, 20))
        self.screen.blit(high_text, (20, 55))
        
        # Controls
        if self.camera_available:
            if MEDIAPIPE_AVAILABLE:
                hint = "Point hand in direction"
            else:
                hint = "Move hand smoothly"
        else:
            hint = "Use Arrow Keys"
        hint_text = self.font_small.render(hint, True, WHITE)
        self.screen.blit(hint_text, (WINDOW_WIDTH - hint_text.get_width() - 20, 20))
        
    def draw(self):
        self.draw_background()
        self.food.draw(self.screen)
        self.snake.draw(self.screen)
        self.update_particles()
        self.draw_ui()
        
        if self.game_over:
            overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
            overlay.set_alpha(200)
            overlay.fill(BLACK)
            self.screen.blit(overlay, (0, 0))
            
            game_over_text = self.font_large.render("GAME OVER!", True, RED)
            score_text = self.font_medium.render(f"Final Score: {self.score}", True, WHITE)
            restart_text = self.font_small.render("Press R to Restart | Q to Quit", True, YELLOW)
            
            self.screen.blit(game_over_text, 
                           (WINDOW_WIDTH // 2 - game_over_text.get_width() // 2, WINDOW_HEIGHT // 2 - 60))
            self.screen.blit(score_text,
                           (WINDOW_WIDTH // 2 - score_text.get_width() // 2, WINDOW_HEIGHT // 2))
            self.screen.blit(restart_text,
                           (WINDOW_WIDTH // 2 - restart_text.get_width() // 2, WINDOW_HEIGHT // 2 + 50))
        
        pygame.display.flip()
        
    def process_gesture(self):
        if not self.camera_available:
            return None
            
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            gesture = self.gesture_detector.detect_gesture(frame)
            
            display_frame = cv2.resize(frame, (400, 300))
            cv2.imshow("Hand Control", display_frame)
            cv2.waitKey(1)
            
            return gesture
        return None
        
    def run(self):
        running = True
        move_counter = 0
        move_speed = 8
        
        print("=" * 60)
        print("SNAKE GAME - ADVANCED HAND CONTROL")
        print("=" * 60)
        if self.camera_available:
            if MEDIAPIPE_AVAILABLE:
                print("\nMediaPipe Hand Control:")
                print("- Point your hand in the direction you want to go")
                print("- Hand tracking is automatic and accurate")
                print("- Works in any lighting condition")
            else:
                print("\nBasic Hand Control:")
                print("- Move your hand smoothly in any direction")
                print("- Keep hand visible in good lighting")
        else:
            print("\nKeyboard Controls:")
            print("- Use Arrow Keys to move")
        print("\nPress R to restart | Q to quit")
        print("=" * 60)
        
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if not self.game_over:
                        if event.key == pygame.K_UP:
                            self.snake.change_direction(UP)
                        elif event.key == pygame.K_DOWN:
                            self.snake.change_direction(DOWN)
                        elif event.key == pygame.K_LEFT:
                            self.snake.change_direction(LEFT)
                        elif event.key == pygame.K_RIGHT:
                            self.snake.change_direction(RIGHT)
                    
                    if event.key == pygame.K_r and self.game_over:
                        self.reset_game()
                    elif event.key == pygame.K_q:
                        running = False
                        
            if not self.game_over:
                gesture = self.process_gesture()
                if gesture:
                    self.snake.change_direction(gesture)
                
                move_counter += 1
                if move_counter >= move_speed:
                    move_counter = 0
                    self.snake.move()
                    
                    if self.snake.eat_food(self.food.position):
                        self.score += 10
                        if self.score > self.high_score:
                            self.high_score = self.score
                        self.create_particles(self.food.position[0], self.food.position[1])
                        self.food.respawn(self.snake.body)
                        
                    if self.snake.check_collision():
                        self.game_over = True
            else:
                self.process_gesture()
                
            self.draw()
            self.clock.tick(60)
            
        self.cleanup()
        
    def reset_game(self):
        self.snake.reset()
        self.food.respawn(self.snake.body)
        self.score = 0
        self.game_over = False
        self.particles = []
        
    def cleanup(self):
        if self.camera_available:
            self.cap.release()
            cv2.destroyAllWindows()
        pygame.quit()

if __name__ == "__main__":
    game = SnakeGame()
    game.run()
