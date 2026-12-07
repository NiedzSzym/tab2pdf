import cv2

obraz = cv2.imread("klatka.png")
szary = cv2.cvtColor(obraz, cv2.COLOR_BGR2GRAY)

print("Kształt kolorowego:", obraz.shape)
print("Kształt szarego:", szary.shape)
print("Piksel [0, 0] kolorowy:", obraz[0, 0], " szary:", szary[0, 0])

cv2.imwrite("klatka_szara.png", szary)

cv2.imshow("Kolorowa", obraz)
cv2.imshow("Szara", szary)
cv2.waitKey(0)
cv2.destroyAllWindows()