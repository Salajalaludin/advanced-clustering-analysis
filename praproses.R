# Fungsi bersama untuk Train_2.rmd dan ABtestingrf.rmd.
# Semua aturan yang dipelajari dari data (batas pencilan, kolom NZV, kolom
# berkorelasi tinggi) hanya dihitung dari data latih, lalu diterapkan apa adanya
# ke data validasi, data uji, dan Dataset B.

kolom_kategori <- c("job", "marital", "education", "default", "housing", "loan",
                    "contact", "month", "day_of_week", "poutcome",
                    "previous_contact", "year")

# Transformasi per baris; tidak memakai informasi dari baris lain maupun target.
siapkan_fitur <- function(df) {
  df$education <- ifelse(grepl("^basic", df$education), "basic", df$education)
  df$previous_contact <- ifelse(df$pdays != 999, "yes", "no")
  df$pdays <- NULL
  df$duration <- NULL # baru diketahui setelah telepon selesai (data leakage)
  df
}

# "unknown" dipertahankan sebagai kategori. Dataset B juga memuat "unknown" dan
# barisnya tidak boleh dibuang, jadi model perlu belajar dari baris semacam itu.
samakan_level <- function(df, acuan) {
  for (kolom in kolom_kategori) {
    level <- sort(unique(as.character(acuan[[kolom]])))
    stopifnot(all(as.character(df[[kolom]]) %in% level))
    df[[kolom]] <- factor(as.character(df[[kolom]]), levels = level)
  }
  df
}

bagi_data <- function(y, seed = 16) {
  set.seed(seed)
  latih <- as.vector(caret::createDataPartition(y, p = 0.6, list = FALSE))
  sisa <- setdiff(seq_along(y), latih)
  validasi <- sisa[as.vector(caret::createDataPartition(y[sisa], p = 0.5, list = FALSE))]
  list(latih = latih, validasi = validasi, uji = setdiff(sisa, validasi))
}

buat_praproses <- function(latih, batas_korelasi = 0.90) {
  batas_campaign <- unname(quantile(latih$campaign, 0.75) + 1.5 * IQR(latih$campaign))
  x <- latih[setdiff(names(latih), "y")]
  x$campaign <- pmin(x$campaign, batas_campaign)
  dummies <- caret::dummyVars(~ ., data = x)
  x <- as.data.frame(predict(dummies, newdata = x))

  nzv <- caret::nearZeroVar(x, names = TRUE)
  x <- x[setdiff(names(x), nzv)]
  korelasi_tinggi <- if (is.null(batas_korelasi)) character(0) else
    caret::findCorrelation(cor(x), cutoff = batas_korelasi, names = TRUE)

  list(batas_campaign = batas_campaign, dummies = dummies, nzv = nzv,
       korelasi_tinggi = korelasi_tinggi, kolom = setdiff(names(x), korelasi_tinggi))
}

terapkan_praproses <- function(aturan, df) {
  df$campaign <- pmin(df$campaign, aturan$batas_campaign)
  as.data.frame(predict(aturan$dummies, newdata = df))[aturan$kolom]
}

hitung_metrik <- function(prob, aktual_yes, threshold) {
  pred <- prob >= threshold
  tp <- sum(pred & aktual_yes); fp <- sum(pred & !aktual_yes)
  fn <- sum(!pred & aktual_yes); tn <- sum(!pred & !aktual_yes)
  data.frame(Threshold = threshold,
             Accuracy = (tp + tn) / length(aktual_yes),
             Precision = if (tp + fp == 0) NA else tp / (tp + fp),
             Recall = tp / (tp + fn),
             Specificity = tn / (tn + fp),
             F1 = 2 * tp / (2 * tp + fp + fn))
}

cari_threshold <- function(prob, aktual_yes, grid = seq(0.05, 0.95, by = 0.01)) {
  f1 <- sapply(grid, function(t) hitung_metrik(prob, aktual_yes, t)$F1)
  grid[which.max(f1)]
}

# Bootstrap berpasangan: interval 95% untuk F1 tiap model dan selisihnya.
bootstrap_f1 <- function(prob_a, thr_a, prob_b, thr_b, aktual_yes, ulangan = 2000, seed = 16) {
  set.seed(seed)
  f1 <- function(pred, y) 2 * sum(pred & y) / (sum(pred) + sum(y))
  pred_a <- prob_a >= thr_a; pred_b <- prob_b >= thr_b
  hasil <- t(replicate(ulangan, {
    i <- sample.int(length(aktual_yes), replace = TRUE)
    c(f1(pred_a[i], aktual_yes[i]), f1(pred_b[i], aktual_yes[i]))
  }))
  rbind(a = quantile(hasil[, 1], c(.025, .975)),
        b = quantile(hasil[, 2], c(.025, .975)),
        selisih = quantile(hasil[, 1] - hasil[, 2], c(.025, .975)))
}
