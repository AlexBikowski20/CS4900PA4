
import random 
from ollama import chat
from tqdm import tqdm
import time 
from anthropic import Anthropic
import os 

from valid_words import VALID_WORDS



GREEN_COLOR =  '\033[32m'
YELLOW_COLOR =  '\033[33m'
LIGHT_GRAY_COLOR = '\033[37m'
RESET_COLOR = '\033[0m'

GREEN = 0
YELLOW = 1
GRAY = 2

WORD_LENGTH = 5
TOTAL_TRIES = 9

PHI = "phi4-mini"
LLAMA = "LLAMA3.2"
MODEL = LLAMA

class Game:
    def __init__(self, start="truth", goal="cigar"):
        self.start = start
        self.current = self.start
        self.goal = goal
        self.lies = []
        self.state = []
        self.current_try = 0
        self.priors = []
        self.file = open("log.txt", 'a')
        self.valids = 0
        self.invalids = 0

    def create_board(self):
        for _ in self.start:
            self.state.append(GRAY)
            self.lies.append(False)

    def fix_state(self):
        for i in range(len(self.start)):
            self.lies[i] = False
            if self.start[i] == self.goal[i]:
                self.state[i] = GREEN
            else:
                try:
                    self.goal.index(self.start[i])
                    self.state[i] = YELLOW
                except ValueError:
                    self.state[i] = GRAY 

    def lie(self):
        index = random.randint(0, WORD_LENGTH-1)
        while (self.lies[index]):
            index = random.randint(0, WORD_LENGTH-1)
        self.lies[index] = True
        if self.state[index] == GREEN:
            self.state[index] += random.randint(1, 2)
        elif self.state[index] == YELLOW:
            self.state[index] += random.randint(1, 2)
            if self.state[index] > GRAY:
                self.state[index] = GREEN
        else:
            self.state[index] = random.randint(0, 1)

    def print(self):
        print("Lies:", self.lies)
        print("State:", self.state)
        out_str = "\t"
        for i in range(len(self.current)):
            out_str += self.current[i]
        print(out_str.upper())

    def play_once(self, move):
        try:
            VALID_WORDS.index(move.lower())
            self.priors.append([self.current, self.state])
            self.current = move 
            self.fix_state()
            self.lie()
            self.current_try += 1
            self.valids += 1
        except ValueError:
            self.file.write(move + " is not a valid guess\n")
            self.invalids += 1

    def game_over(self):
        if self.current == self.goal:
            return True
        if self.current_try >= TOTAL_TRIES:
            return True
        return False
    
    def won_game(self):
        return (self.current == self.goal)


def ask_ollama(game : Game):

    question = "You are playing Fibble. The last guess is: " + str(game.current) + ". \n"
    question += "The current state is " + str(game.state) + " where GREEN=2, YELLOW=1, and GRAY=0.\n"
    question += "There is one lie. It is try " + str(game.current_try) + ".\n"
    question += "Here are the prior game states: " + str(game.priors) + ".\n"
    question += "The word guessed must have five letters only. Do NOT guess the current word.\n"
    question += "\nOutput only the word you guess."

    r = chat(
    model=MODEL, 
    messages = [{'role': 'user', 
                'content':question}],
    think=False,
    )
    game.file.write("LLM tries:" + r['message']['content'] + "\n")
    return r['message']['content'], len(question)

def ask_claude(game):
    
    question = "You are playing Fibble. The last guess is: " + str(game.current) + ". \n"
    question += "The current state is " + str(game.state) + " where GREEN=2, YELLOW=1, and GRAY=0.\n"
    question += "There is one lie. It is try " + str(game.current_try) + ".\n"
    question += "Here are the prior game states: " + str(game.priors) + ".\n"
    question += "The word guessed must have five letters only. Do NOT guess the current word.\n"
    question += "\nOutput **ONLY** the word you guess. Just the word. Nothing else"
    question += "Provide only the final answer. Just output. <output_format>WORD</output_format>"

    client = Anthropic(
    api_key=os.environ.get("ANTHROPIC_API_KEY"),  # This is the default and can be omitted
    )

    message = client.messages.create(
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": question,
            }
        ],
        model="claude-sonnet-4-5-20250929",
    )

    
    start = message.content[0].text.find('>') + 1
    end =  message.content[0].text.find('<',start )  
    game.file.write(message.content[0].text[start:end] + "\n")
    return message.content[0].text[start:end], len(question)

def play_game():

    start = VALID_WORDS[random.randint(0, len(VALID_WORDS))]
    goal = VALID_WORDS[random.randint(0, len(VALID_WORDS))]
    while goal == start:
        goal = VALID_WORDS[random.randint(0, len(VALID_WORDS))]

    game = Game(start=start, goal=goal)
    game.create_board()
    game.fix_state()
    game.lie()

    total_llm_calls = 0
    total_size = 0

    while not game.game_over():
        game.file.write('-------------------------------\n')
        st = time.time()
        word, size = ask_claude(game)
        total_time = time.time() - st 
        total_size += size
        total_llm_calls += 1
        game.play_once(word)
    
    game.file.close()
    return game.won_game(), game.current_try, total_llm_calls, total_time, game.valids, game.invalids, total_size

def play_games(count=1000):
    wins = 0
    total_tries = 0
    total_llm_calls = 0
    total_llm_time = 0
    total_valid = 0
    total_invalid = 0
    total_size = 0
    for _ in tqdm(range(count)):
        result, tries, llm_calls, llm_time, valid, invalid, size = play_game()
        total_tries += tries
        total_llm_calls += llm_calls
        total_llm_time += llm_time
        total_valid += valid
        total_invalid += invalid
        total_size += size
        if result:
            wins += 1
    print("Total wins:", wins)
    print("Win Rate:", wins / count)
    print("Total tries:", total_tries)
    print("Total llm calls:", total_llm_calls)
    print("Total llm time:", total_llm_time)
    print("Valid t invalid:", total_valid, total_invalid)
    print("Size:", total_size)

if __name__ == "__main__":
    f = open('log.txt', 'w')
    f.close()
    play_games(10)
        

