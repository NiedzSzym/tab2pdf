import cv2

obraz = cv2.imread("klatka.png")

if obraz is None:
    print("Nie udało się wczytać pliku. Sprawdź nazwę i folder.")
else:
    print("Typ:", type(obraz))
    print("Kształt (wysokość, szerokość, kanały):", obraz.shape)
    print("Typ liczb:", obraz.dtype)
    print("Piksel w lewym górnym rogu [0, 0]:", obraz[0, 0])
    print("Piksel na środku:", obraz[obraz.shape[0] // 2, obraz.shape[1] // 2])
    print("Fragment 3x3 z lewego górnego rogu:")
    print(obraz[0:3, 0:3])