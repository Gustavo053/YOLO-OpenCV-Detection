
import cv2
import time
from ultralytics import YOLO

# ==========================================
# 1. CARREGAMENTO DO MODELO YOLO
# ==========================================

# Modelo YOLO pré-treinado
model = YOLO("yolo11n.pt")

# ==========================================
# 2. INICIALIZAÇÃO DA WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

# Verifica se a webcam foi aberta
if not cap.isOpened():
    print("Erro: Não foi possível acessar a webcam.")
    exit()

# Resolução desejada
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ==========================================
# 3. LOOP DE DETECÇÃO EM TEMPO REAL
# ==========================================

prev_time = time.time()

while True:

    # Captura um frame da webcam
    ret, frame = cap.read()

    if not ret:
        print("Erro ao capturar o frame.")
        break

    # ======================================
    # 4. DETECÇÃO DE OBJETOS COM YOLO
    # ======================================

    results = model(
        frame,
        conf=0.5,
        verbose=False
    )

    # Desenha caixas, nomes e confiança
    annotated_frame = results[0].plot()

    # ======================================
    # 5. CÁLCULO DO FPS
    # ======================================

    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    # Exibe FPS na imagem
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # ======================================
    # 6. EXIBIÇÃO DO VÍDEO
    # ======================================

    cv2.imshow(
        "Deteccao de Objetos - YOLO",
        annotated_frame
    )

    # ======================================
    # 7. CONTROLE DE ENCERRAMENTO
    # ======================================

    key = cv2.waitKey(1) & 0xFF

    # Pressione Q ou ESC para sair
    if key == ord('q') or key == 27:
        break

# ==========================================
# 8. LIBERAÇÃO DOS RECURSOS
# ==========================================

cap.release()
cv2.destroyAllWindows()

print("Programa encerrado.")