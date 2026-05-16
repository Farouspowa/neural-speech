// ═══════════════════════════════════════════════════════════════
//  Neural Speech — FP6 FINAL
//  Arduino DUE + MAX4466/MAX9814
// ═══════════════════════════════════════════════════════════════

#include <math.h>

#include "weights.h"
#include "norm.h"

#define MIC_PIN        A0
#define DAC_PIN        DAC0
#define BUTTON_PIN     2

#define LED_PIKACHU    6
#define LED_RONFLEX    8   // ← bleu sur D8
#define LED_SALAMECHE  7   // ← rouge sur D7

#define SAMPLE_RATE      32000
#define DOWNSAMPLE_RATIO     4
#define FIR_ORDER           32

// ═══════════════════════════════════════════════════════════════
//  FILTRE FIR
// ═══════════════════════════════════════════════════════════════

const int32_t firCoeffsQ15[FIR_ORDER] = {
     -29,  -49,  -59,  -24,   86,
     263,  502,  760,  982, 1095,
    1033,  760,  288, -301, -895,
   -1357,-1540,-1357, -895, -301,
     288,  760, 1033, 1095,  982,
     760,  502,  263,   86,  -24,
     -59,  -49
};

int16_t circularBuffer[FIR_ORDER] = {0};
volatile int bufferIndex = 0;

// ═══════════════════════════════════════════════════════════════
//  AUDIO BUFFER
// ═══════════════════════════════════════════════════════════════

#define OUTPUT_BUFFER_SIZE 8000

int16_t outputBuffer[OUTPUT_BUFFER_SIZE];

volatile int outputIndex = 0;
volatile bool recording = false;
volatile bool bufferFull = false;
volatile bool bufferJustFull = false;

// ═══════════════════════════════════════════════════════════════
//  MFCC
// ═══════════════════════════════════════════════════════════════

#define FRAME_SIZE   256
#define HOP          128
#define N_FRAMES     ((OUTPUT_BUFFER_SIZE - FRAME_SIZE) / HOP + 1)

#define N_MEL        26
#define N_MFCC       13

#define INPUT_SIZE   (N_FRAMES * N_MFCC)

float frame[FRAME_SIZE];

float fft_real[FRAME_SIZE];
float fft_imag[FRAME_SIZE];

float power[FRAME_SIZE / 2 + 1];

float mel_energy[N_MEL];
float mfcc_frame[N_MFCC];

float mfcc_matrix[N_FRAMES][N_MFCC];

float nn_input[INPUT_SIZE];

// ═══════════════════════════════════════════════════════════════
//  FILTRE FIR
// ═══════════════════════════════════════════════════════════════

int16_t applyFIR_int(int16_t newSamp) {

    circularBuffer[bufferIndex] = newSamp;

    bufferIndex = (bufferIndex + 1) % FIR_ORDER;

    int32_t acc = 0;
    int idx = bufferIndex;

    for (int k = 0; k < FIR_ORDER; k++) {

        if (idx == 0) idx = FIR_ORDER - 1;
        else idx--;

        acc += (int32_t)firCoeffsQ15[k] * circularBuffer[idx];
    }

    return (int16_t)(acc >> 15);
}

// ═══════════════════════════════════════════════════════════════
//  ISR 32kHz
// ═══════════════════════════════════════════════════════════════

void TC3_Handler() {

    TC_GetStatus(TC1, 0);

    int16_t raw = analogRead(MIC_PIN);

    int16_t filtered = applyFIR_int(raw - 2048);

    static int dsCount = 0;

    if (++dsCount >= DOWNSAMPLE_RATIO) {

        dsCount = 0;

        int16_t dac_val = constrain(filtered + 2048, 0, 4095);

        analogWrite(DAC_PIN, dac_val);

        if (recording && !bufferFull) {

            outputBuffer[outputIndex++] = dac_val;

            if (outputIndex >= OUTPUT_BUFFER_SIZE) {

                recording = false;
                bufferFull = true;
                bufferJustFull = true;
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════
//  MFCC
// ═══════════════════════════════════════════════════════════════

void extract_frame(int frame_idx) {

    int start = frame_idx * HOP;

    for (int i = 0; i < FRAME_SIZE; i++) {

        frame[i] =
            (float)(outputBuffer[start + i] - 2048) / 2048.0f;
    }
}

void preemphasis(float alpha = 0.97f) {

    for (int i = FRAME_SIZE - 1; i > 0; i--) {

        frame[i] -= alpha * frame[i - 1];
    }
}

void apply_hamming() {

    for (int i = 0; i < FRAME_SIZE; i++) {

        frame[i] *=
            0.54f - 0.46f * cosf(2.0f * M_PI * i / (FRAME_SIZE - 1));
    }
}

void fft(float *real, float *imag, int N) {

    int j = 0;

    for (int i = 1; i < N; i++) {

        int bit = N >> 1;

        for (; j & bit; bit >>= 1) j ^= bit;

        j ^= bit;

        if (i < j) {

            float tr = real[i];
            real[i] = real[j];
            real[j] = tr;

            float ti = imag[i];
            imag[i] = imag[j];
            imag[j] = ti;
        }
    }

    for (int len = 2; len <= N; len <<= 1) {

        float ang = -2.0f * M_PI / len;

        float wR = cosf(ang);
        float wI = sinf(ang);

        for (int i = 0; i < N; i += len) {

            float curR = 1.0f;
            float curI = 0.0f;

            for (int k = 0; k < len / 2; k++) {

                float uR = real[i+k];
                float uI = imag[i+k];

                float vR =
                    real[i+k+len/2] * curR -
                    imag[i+k+len/2] * curI;

                float vI =
                    real[i+k+len/2] * curI +
                    imag[i+k+len/2] * curR;

                real[i+k] = uR + vR;
                imag[i+k] = uI + vI;

                real[i+k+len/2] = uR - vR;
                imag[i+k+len/2] = uI - vI;

                float newR = curR * wR - curI * wI;

                curI = curR * wI + curI * wR;
                curR = newR;
            }
        }
    }
}

void compute_power_spectrum() {

    for (int i = 0; i < FRAME_SIZE; i++) {

        fft_real[i] = frame[i];
        fft_imag[i] = 0.0f;
    }

    fft(fft_real, fft_imag, FRAME_SIZE);

    for (int i = 0; i <= FRAME_SIZE / 2; i++) {

        power[i] =
            fft_real[i]*fft_real[i] +
            fft_imag[i]*fft_imag[i];
    }
}

float mel_from_hz(float hz) {

    return 2595.0f * log10f(1.0f + hz / 700.0f);
}

float hz_from_mel(float mel) {

    return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
}

void apply_mel_filterbank() {

    float f_min = 0.0f;
    float f_max = 4000.0f;

    float mel_min = mel_from_hz(f_min);
    float mel_max = mel_from_hz(f_max);

    float mel_points[N_MEL + 2];

    for (int i = 0; i < N_MEL + 2; i++) {

        mel_points[i] =
            mel_min +
            i * (mel_max - mel_min) / (N_MEL + 1);
    }

    int bin[N_MEL + 2];

    for (int i = 0; i < N_MEL + 2; i++) {

        bin[i] =
            (int)((FRAME_SIZE + 1) *
            hz_from_mel(mel_points[i]) / 8000.0f);
    }

    for (int m = 0; m < N_MEL; m++) {

        mel_energy[m] = 0.0f;

        for (int k = bin[m]; k < bin[m+1]; k++) {

            mel_energy[m] +=
                (float)(k - bin[m]) /
                (bin[m+1] - bin[m]) * power[k];
        }

        for (int k = bin[m+1]; k <= bin[m+2]; k++) {

            mel_energy[m] +=
                (float)(bin[m+2] - k) /
                (bin[m+2] - bin[m+1]) * power[k];
        }

        mel_energy[m] = logf(mel_energy[m] + 1e-10f);
    }
}

void compute_dct() {

    for (int n = 0; n < N_MFCC; n++) {

        mfcc_frame[n] = 0.0f;

        for (int m = 0; m < N_MEL; m++) {

            mfcc_frame[n] +=
                mel_energy[m] *
                cosf(M_PI * n * (m + 0.5f) / N_MEL);
        }
    }
}

void compute_all_mfcc() {

    for (int f = 0; f < N_FRAMES; f++) {

        extract_frame(f);

        preemphasis();

        apply_hamming();

        compute_power_spectrum();

        apply_mel_filterbank();

        compute_dct();

        for (int c = 0; c < N_MFCC; c++) {

            mfcc_matrix[f][c] = mfcc_frame[c];
        }
    }
}

// ═══════════════════════════════════════════════════════════════
//  NN
// ═══════════════════════════════════════════════════════════════

float relu(float x) {

    return x > 0 ? x : 0;
}

void normalize_input() {

    int idx = 0;

    for (int f = 0; f < N_FRAMES; f++) {

        for (int c = 0; c < N_MFCC; c++) {

            nn_input[idx] =
                (mfcc_matrix[f][c] - DATASET_MEAN) /
                DATASET_STD;

            idx++;
        }
    }
}

// ═══════════════════════════════════════════════════════════════
//  RELU
// ═══════════════════════════════════════════════════════════════


// ═══════════════════════════════════════════════════════════════
//  PREDICTION NN
// ═══════════════════════════════════════════════════════════════

void predict_word() {

    normalize_input();

    // ───── Layer 1 ─────

    float l1[32];

    for (int i = 0; i < 32; i++) {

        float sum = dense1_bias[i];

        for (int j = 0; j < INPUT_SIZE; j++) {

            sum += nn_input[j] *
                   dense1_weights[j * 32 + i];
        }

        l1[i] = relu(sum);
    }

    // ───── Layer 2 ─────

    float l2[16];

    for (int i = 0; i < 16; i++) {

        float sum = dense2_bias[i];

        for (int j = 0; j < 32; j++) {

            sum += l1[j] *
                   dense2_weights[j * 16 + i];
        }

        l2[i] = relu(sum);
    }

    // ───── Output ─────

    float out[3];

    for (int i = 0; i < 3; i++) {

        float sum = dense3_bias[i];

        for (int j = 0; j < 16; j++) {

            sum += l2[j] *
                   dense3_weights[j * 3 + i];
        }

        out[i] = sum;
    }

    // ───── ARGMAX ─────

    int best = 0;

    if (out[1] > out[0]) best = 1;
    if (out[2] > out[best]) best = 2;

    digitalWrite(LED_PIKACHU, LOW);
    digitalWrite(LED_RONFLEX, LOW);
    digitalWrite(LED_SALAMECHE, LOW);

    Serial.println("====== RESULT ======");

    if (best == 0) {

        digitalWrite(LED_PIKACHU, HIGH);
        Serial.println("PIKACHU");
    }

    else if (best == 1) {

        digitalWrite(LED_RONFLEX, HIGH);
        Serial.println("RONFLEX");
    }

    else {

        digitalWrite(LED_SALAMECHE, HIGH);
        Serial.println("SALAMECHE");
    }
}

// ═══════════════════════════════════════════════════════════════
//  SETUP
// ═══════════════════════════════════════════════════════════════

void setup() {

    Serial.begin(115200);

    pinMode(BUTTON_PIN, INPUT_PULLUP);

    pinMode(LED_PIKACHU, OUTPUT);
    pinMode(LED_RONFLEX, OUTPUT);
    pinMode(LED_SALAMECHE, OUTPUT);

    analogReadResolution(12);
    analogWriteResolution(12);

    pmc_enable_periph_clk(ID_TC3);

    TC_Configure(
        TC1,
        0,
        TC_CMR_TCCLKS_TIMER_CLOCK1 |
        TC_CMR_WAVSEL_UP_RC
    );

    TC1->TC_CHANNEL[0].TC_RC =
        (VARIANT_MCK / 2) / SAMPLE_RATE;

    TC1->TC_CHANNEL[0].TC_IER = TC_IER_CPCS;

    NVIC_EnableIRQ(TC3_IRQn);

    TC_Start(TC1, 0);

    Serial.println("=== FP6 READY ===");
}

// ═══════════════════════════════════════════════════════════════
//  LOOP
// ═══════════════════════════════════════════════════════════════

void loop() {

    static bool lastBtn = HIGH;

    bool btn = digitalRead(BUTTON_PIN);

    if (lastBtn == HIGH && btn == LOW) {

        noInterrupts();

        outputIndex = 0;
        bufferFull = false;
        recording = true;

        interrupts();

        Serial.println("Parle !");
    }

    lastBtn = btn;

    if (bufferJustFull) {

        bufferJustFull = false;

        Serial.println("MFCC...");

        compute_all_mfcc();

        predict_word();
    }
}