from cv import *
from better import *
from modules.features import change

def main():
    chances = out_of_fold([change(x) for x in xs], boost)
    for threshold in (0.5, 0.6, 0.7):
        print(threshold, round(score(chances, threshold=threshold, width=5), 3))


if __name__ == "__main__":
    main()
