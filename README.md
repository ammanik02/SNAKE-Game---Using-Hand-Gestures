# Snake Game with Hand Gesture Control

A classic Snake game controlled by hand gestures using your webcam!

## Features
- Hand gesture-based controls (no keyboard needed)
- Automatic camera activation when game starts
- Real-time hand tracking visualization
- Classic snake gameplay with score tracking

## Installation

1. Install the required packages:
```bash
pip install -r requirements.txt
```

## How to Play

1. Run the game:
```bash
python snake_game.py
```

2. The game will automatically activate your camera

3. Control the snake with hand gestures:
   - **Point fingers RIGHT** → Snake moves right
   - **Point fingers LEFT** → Snake moves left
   - **Point fingers UP** → Snake moves up
   - **Point fingers DOWN** → Snake moves down

4. Tips for best gesture detection:
   - Keep your hand visible in the camera
   - Use clear pointing gestures with index and middle fingers
   - Maintain good lighting
   - Keep hand at a comfortable distance from camera

5. Press **R** to restart after game over

## Game Rules
- Eat the red food to grow and score points
- Don't hit the walls
- Don't run into yourself
- Each food gives you 10 points

Enjoy playing!
