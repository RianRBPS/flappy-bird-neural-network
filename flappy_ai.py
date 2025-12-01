import pygame
import random
import math
import sys

# ========= CONFIG =========
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
GROUND_Y = SCREEN_HEIGHT - 80

POP_SIZE = 30
ELITE_COUNT = 5
PIPE_GAP = 150
PIPE_WIDTH = 80
PIPE_INTERVAL = 120  # frames between pipes

GRAVITY = 0.5
JUMP_VELOCITY = -8

INPUT_SIZE = 3   # dx, dy, vel
HIDDEN_SIZE = 4
OUTPUT_SIZE = 1

MUTATION_RATE = 0.1
MUTATION_MAG = 0.5

BASE_PIPE_SPEED = 4
MAX_PIPE_SPEED = 100
TIME_SPEED_FACTOR = 0.010  # speed increase per frame
GEN_SPEED_FACTOR = 0.4      # extra speed per generation

pygame.init()
FONT = pygame.font.SysFont("consolas", 20)
CLOCK = pygame.time.Clock()

# ========= NEURAL NET =========
def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

class NeuralNet:
    def __init__(self):
        # Input -> Hidden
        self.w_ih = [[random.uniform(-1, 1) for _ in range(HIDDEN_SIZE)]
                     for _ in range(INPUT_SIZE)]
        self.b_h = [0.0 for _ in range(HIDDEN_SIZE)]
        # Hidden -> Output
        self.w_ho = [random.uniform(-1, 1) for _ in range(HIDDEN_SIZE)]
        self.b_o = 0.0

    def copy(self):
        nn = NeuralNet()
        nn.w_ih = [row[:] for row in self.w_ih]
        nn.b_h = self.b_h[:]
        nn.w_ho = self.w_ho[:]
        nn.b_o = self.b_o
        return nn

    def mutate(self, rate, mag):
        for i in range(INPUT_SIZE):
            for h in range(HIDDEN_SIZE):
                if random.random() < rate:
                    self.w_ih[i][h] += random.uniform(-mag, mag)
        for h in range(HIDDEN_SIZE):
            if random.random() < rate:
                self.b_h[h] += random.uniform(-mag, mag)
        for h in range(HIDDEN_SIZE):
            if random.random() < rate:
                self.w_ho[h] += random.uniform(-mag, mag)
        if random.random() < rate:
            self.b_o += random.uniform(-mag, mag)

    def forward(self, inputs, return_hidden=False):
        # inputs: list length INPUT_SIZE
        hidden = [0.0] * HIDDEN_SIZE
        for h in range(HIDDEN_SIZE):
            s = self.b_h[h]
            for i in range(INPUT_SIZE):
                s += inputs[i] * self.w_ih[i][h]
            hidden[h] = math.tanh(s)

        s = self.b_o
        for h in range(HIDDEN_SIZE):
            s += hidden[h] * self.w_ho[h]
        out = sigmoid(s)

        if return_hidden:
            return out, hidden
        return out

# ========= GAME OBJECTS =========
class Pipe:
    def __init__(self, x, speed):
        self.x = x
        self.width = PIPE_WIDTH
        self.gap_y = random.randint(120, SCREEN_HEIGHT - 200)
        self.passed = False
        self.speed = speed

    def update(self):
        self.x -= self.speed

    def draw(self, screen):
        # upper
        top_rect = pygame.Rect(self.x, 0, self.width, self.gap_y - PIPE_GAP // 2)
        # lower
        bottom_rect = pygame.Rect(self.x, self.gap_y + PIPE_GAP // 2,
                                  self.width, SCREEN_HEIGHT - (self.gap_y + PIPE_GAP // 2))
        pygame.draw.rect(screen, (0, 200, 0), top_rect)
        pygame.draw.rect(screen, (0, 200, 0), bottom_rect)

    def collides(self, x, y, radius):
        # simple circle vs rect collision on both pipes
        bird_rect = pygame.Rect(x - radius, y - radius, radius*2, radius*2)
        top_rect = pygame.Rect(self.x, 0, self.width, self.gap_y - PIPE_GAP // 2)
        bottom_rect = pygame.Rect(self.x, self.gap_y + PIPE_GAP // 2,
                                  self.width, SCREEN_HEIGHT - (self.gap_y + PIPE_GAP // 2))
        return bird_rect.colliderect(top_rect) or bird_rect.colliderect(bottom_rect)

class Bird:
    def __init__(self, net=None):
        self.x = 150
        self.y = SCREEN_HEIGHT // 2
        self.vy = 0.0
        self.radius = 10
        self.alive = True
        self.fitness = 0.0
        self.score = 0
        self.color = (random.randint(50, 255),
                      random.randint(50, 255),
                      random.randint(50, 255))
        self.net = net if net is not None else NeuralNet()

        # For visualization (last activations)
        self.last_inputs = [0.0] * INPUT_SIZE
        self.last_hidden = [0.0] * HIDDEN_SIZE
        self.last_output = 0.0

    def clone(self):
        b = Bird(self.net.copy())
        return b

    def reset(self):
        self.x = 150
        self.y = SCREEN_HEIGHT // 2
        self.vy = 0.0
        self.alive = True
        self.fitness = 0
        self.score = 0
        self.last_inputs = [0.0] * INPUT_SIZE
        self.last_hidden = [0.0] * HIDDEN_SIZE
        self.last_output = 0.0

    def update(self, pipes):
        if not self.alive:
            return
        # choose nearest pipe in front
        nearest = None
        min_dx = 999999
        for p in pipes:
            dx = p.x + p.width - self.x
            if dx >= 0 and dx < min_dx:
                min_dx = dx
                nearest = p

        if nearest is None:
            inputs = [0.0, 0.0, self.vy / 10.0]
        else:
            dx = (nearest.x - self.x) / SCREEN_WIDTH
            dy = (nearest.gap_y - self.y) / SCREEN_HEIGHT
            vel = self.vy / 10.0
            inputs = [dx, dy, vel]

        # store activations for HUD
        self.last_inputs = inputs
        out, hidden = self.net.forward(inputs, return_hidden=True)
        self.last_hidden = hidden
        self.last_output = out

        if out > 0.5:
            self.vy = JUMP_VELOCITY

        # physics
        self.vy += GRAVITY
        self.y += self.vy

        # collisions with ground or ceiling
        if self.y - self.radius <= 0 or self.y + self.radius >= GROUND_Y:
            self.alive = False
            return

        # collisions with pipes
        for p in pipes:
            if p.collides(self.x, self.y, self.radius):
                self.alive = False
                break

        self.fitness += 1  # simple fitness: frames alive

    def draw(self, screen):
        if not self.alive:
            return
        pygame.draw.circle(screen, self.color, (int(self.x), int(self.y)), self.radius)

# ========= GA FUNCTIONS =========
def next_generation(birds):
    birds_sorted = sorted(birds, key=lambda b: b.fitness, reverse=True)
    elites = birds_sorted[:ELITE_COUNT]
    best = elites[0]
    new_birds = []

    # keep elites (fresh clones)
    for e in elites:
        child = e.clone()
        new_birds.append(child)

    # fill rest with mutated children
    while len(new_birds) < POP_SIZE:
        parent = random.choice(elites)
        child = parent.clone()
        child.net.mutate(MUTATION_RATE, MUTATION_MAG)
        new_birds.append(child)

    # reset
    for b in new_birds:
        b.reset()
    return new_birds, best.fitness

# ========= HUD / NETWORK DRAWING =========
def draw_text(screen, text, x, y, color=(255, 255, 255)):
    img = FONT.render(text, True, color)
    screen.blit(img, (x, y))

def draw_network(screen, net, origin_x, origin_y,
                 activations_input=None, activations_hidden=None,
                 activation_output=None, width=260, height=200):
    # fallback if no activations yet
    if activations_input is None:
        activations_input = [0.0] * INPUT_SIZE
    if activations_hidden is None:
        activations_hidden = [0.0] * HIDDEN_SIZE
    if activation_output is None:
        activation_output = 0.0

    # positions of layers
    input_y_positions = [origin_y + 40 + i * 40 for i in range(INPUT_SIZE)]
    hidden_y_positions = [origin_y + 30 + i * 40 for i in range(HIDDEN_SIZE)]
    output_y = origin_y + 100

    input_x = origin_x + 30
    hidden_x = origin_x + 120
    output_x = origin_x + 210

    # compute max "signal strength" for normalization
    max_strength = 0.001
    for i in range(INPUT_SIZE):
        for h in range(HIDDEN_SIZE):
            strength = abs(net.w_ih[i][h] * activations_input[i])
            max_strength = max(max_strength, strength)
    for h in range(HIDDEN_SIZE):
        strength = abs(net.w_ho[h] * activations_hidden[h])
        max_strength = max(max_strength, strength)

    # Input -> Hidden
    for i in range(INPUT_SIZE):
        for h in range(HIDDEN_SIZE):
            w = net.w_ih[i][h]
            strength = abs(w * activations_input[i])
            norm = min(1.0, strength / max_strength)

            base_color = (0, 255, 0) if w >= 0 else (255, 0, 0)
            factor = 0.3 + 0.7 * norm  # brightness
            color = (
                int(base_color[0] * factor),
                int(base_color[1] * factor),
                int(base_color[2] * factor),
            )
            width_line = 1 + int(3 * norm)

            start = (input_x, input_y_positions[i])
            end = (hidden_x, hidden_y_positions[h])
            pygame.draw.line(screen, color, start, end, width_line)

    # Hidden -> Output
    for h in range(HIDDEN_SIZE):
        w = net.w_ho[h]
        strength = abs(w * activations_hidden[h])
        norm = min(1.0, strength / max_strength)

        base_color = (0, 255, 0) if w >= 0 else (255, 0, 0)
        factor = 0.3 + 0.7 * norm
        color = (
            int(base_color[0] * factor),
            int(base_color[1] * factor),
            int(base_color[2] * factor),
        )
        width_line = 1 + int(3 * norm)

        start = (hidden_x, hidden_y_positions[h])
        end = (output_x, output_y)
        pygame.draw.line(screen, color, start, end, width_line)

    # draw nodes (brightness from activation)
    # inputs
    for i in range(INPUT_SIZE):
        norm = min(1.0, abs(activations_input[i]))
        gray = int(80 + 175 * norm)
        pygame.draw.circle(screen, (gray, gray, gray),
                           (input_x, input_y_positions[i]), 8, 0)

    # hidden
    for h in range(HIDDEN_SIZE):
        norm = min(1.0, abs(activations_hidden[h]))
        gray = int(80 + 175 * norm)
        pygame.draw.circle(screen, (gray, gray, gray),
                           (hidden_x, hidden_y_positions[h]), 8, 0)

    # output
    norm = min(1.0, abs(activation_output))
    yellow = (int(150 + 105 * norm), int(150 + 105 * norm), 0)
    pygame.draw.circle(screen, yellow,
                       (output_x, output_y), 10, 0)

    # labels
    labels = ["dx", "dy", "vy"]
    for i, lab in enumerate(labels[:INPUT_SIZE]):
        draw_text(screen, lab, input_x - 25, input_y_positions[i] - 8, (220, 220, 220))
    draw_text(screen, "jump", output_x - 25, output_y - 8, (255, 255, 0))

# ========= MAIN LOOP =========
def main():
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.setCaption = pygame.display.set_caption("Flappy Bird - Neuroevolution")

    generation = 1
    birds = [Bird() for _ in range(POP_SIZE)]

    pipe_speed = BASE_PIPE_SPEED
    pipes = [Pipe(SCREEN_WIDTH + 200, pipe_speed)]
    frame_counter = 0

    best_ever_fitness = 0
    best_gen_fitness = 0

    running = True
    while running:
        CLOCK.tick(60)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        frame_counter += 1

        # Speed increases with time in this gen and with generation number
        time_factor = frame_counter * TIME_SPEED_FACTOR
        gen_factor = (generation - 1) * GEN_SPEED_FACTOR
        pipe_speed = BASE_PIPE_SPEED + time_factor + gen_factor
        pipe_speed = min(pipe_speed, MAX_PIPE_SPEED)

        # Spawn pipes
        if frame_counter % PIPE_INTERVAL == 0:
            pipes.append(Pipe(SCREEN_WIDTH + 50, pipe_speed))

        # Update pipes
        for p in pipes:
            p.speed = pipe_speed  # keep them synced with current speed
            p.update()
        pipes = [p for p in pipes if p.x + p.width > 0]

        # Update birds
        alive_count = 0
        for b in birds:
            if b.alive:
                b.update(pipes)
            if b.alive:
                alive_count += 1

        # If all dead: new generation
        if alive_count == 0:
            birds, best_gen_fitness = next_generation(birds)
            best_ever_fitness = max(best_ever_fitness, best_gen_fitness)
            generation += 1
            frame_counter = 0
            # initial speed for new generation (time_factor = 0)
            pipe_speed = BASE_PIPE_SPEED + (generation - 1) * GEN_SPEED_FACTOR
            pipe_speed = min(pipe_speed, MAX_PIPE_SPEED)
            pipes = [Pipe(SCREEN_WIDTH + 200, pipe_speed)]

        # Drawing
        screen.fill((30, 30, 30))

        # Ground
        pygame.draw.rect(screen, (150, 100, 50),
                         (0, GROUND_Y, SCREEN_WIDTH, SCREEN_HEIGHT - GROUND_Y))

        # Game area border (left side)
        game_width = int(SCREEN_WIDTH * 0.65)
        pygame.draw.rect(screen, (80, 80, 80), (0, 0, game_width, SCREEN_HEIGHT), 2)

        # Draw pipes
        for p in pipes:
            p.draw(screen)

        # Draw birds
        for b in birds:
            b.draw(screen)

        # HUD area (right)
        hud_x = game_width + 10
        pygame.draw.rect(screen, (50, 50, 50),
                         (game_width, 0, SCREEN_WIDTH - game_width, SCREEN_HEIGHT))

        draw_text(screen, f"Gen: {generation}", hud_x, 20)
        draw_text(screen, f"Alive: {alive_count}/{POP_SIZE}", hud_x, 50)
        draw_text(screen, f"Best gen fit: {int(best_gen_fitness)}", hud_x, 80)
        draw_text(screen, f"Best ever: {int(best_ever_fitness)}", hud_x, 110)
        draw_text(screen, f"Speed: {pipe_speed:.1f}", hud_x, 140)

        # Best bird of current gen (for network viz)
        best_bird = max(birds, key=lambda b: b.fitness)
        draw_text(screen, "Best NN:", hud_x, 170)
        draw_network(
            screen,
            best_bird.net,
            hud_x,
            190,
            activations_input=best_bird.last_inputs,
            activations_hidden=best_bird.last_hidden,
            activation_output=best_bird.last_output,
        )

        pygame.display.flip()

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
