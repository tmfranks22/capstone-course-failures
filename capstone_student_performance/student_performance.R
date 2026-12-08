# Predicting course failure from the UCI "Student Performance" data
# (Cortez and Silva, 2008; https://archive.ics.uci.edu/dataset/320/student+performance)

# 0. Packages and folders 

pkgs <- c("tidyverse", "caret", "randomForest", "rpart", "e1071", "pROC")
for (p in pkgs) {
  if (!require(p, character.only = TRUE)) {
    install.packages(p, repos = "http://cran.us.r-project.org")
    library(p, character.only = TRUE)
  }
}

dir.create("data",    showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)
dir.create("results", showWarnings = FALSE)


# 1. Load the data 

mat_file <- file.path("data", "student-mat.csv")
por_file <- file.path("data", "student-por.csv")

if (!all(file.exists(c(mat_file, por_file)))) {
  url     <- "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
  tmp_dir <- tempfile("student"); dir.create(tmp_dir)
  zipfile <- file.path(tmp_dir, "download.zip")
  download.file(url, zipfile, mode = "wb")
  unzip(zipfile, exdir = tmp_dir)
  for (z in setdiff(list.files(tmp_dir, "\\.zip$", recursive = TRUE, full.names = TRUE), zipfile))
    unzip(z, exdir = tmp_dir)
  found <- list.files(tmp_dir, "^student-(mat|por)\\.csv$", recursive = TRUE, full.names = TRUE)
  file.copy(found, "data", overwrite = TRUE)
}

# The files use semicolons as separators. 
math <- read.csv(mat_file, sep = ";", stringsAsFactors = TRUE) %>% mutate(subject = "Math")
port <- read.csv(por_file, sep = ";", stringsAsFactors = TRUE) %>% mutate(subject = "Portuguese")

# Both files have the same 33 columns, so they can be combined. 
students <- bind_rows(math, port) %>% mutate(subject = factor(subject))


# 2. Outcome and student ID

students <- students %>%
  mutate(result = factor(ifelse(G3 < 10, "Fail", "Pass"), levels = c("Fail", "Pass")))

# About 380 students took both courses and appear once in each file. Their two
# records are strongly related, so one in training and one in test would leak
# information. The data authors suggest matching on these 13 attributes; the
# match is used as a student ID for all splitting below.
id_vars <- c("school", "sex", "age", "address", "famsize", "Pstatus", "Medu",
             "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet")
students$student <- as.integer(factor(do.call(paste, c(students[id_vars], sep = "|"))))

print(students %>% group_by(subject) %>%
        summarise(records = n(), fails = sum(result == "Fail"),
                  fail_rate = round(mean(result == "Fail"), 3)))


# 3. Exploratory plots 

theme_set(theme_minimal(base_size = 11))

# Grade distribution by course; the dashed line sits between 9 and 10
fig1 <- ggplot(students, aes(G3, fill = result)) +
  geom_histogram(binwidth = 1, colour = "white") +
  geom_vline(xintercept = 9.5, linetype = "dashed") +
  facet_wrap(~subject, ncol = 1, scales = "free_y") +
  scale_fill_manual(values = c(Fail = "red", Pass = "blue")) +
  labs(x = "Final grade G3 (0 to 20)", y = "Number of students", fill = NULL,
       title = "Final grades by course (dashed line is the pass mark)")
ggsave("figures/fig1_grades.png", fig1, width = 6.5, height = 4.5, dpi = 150)

# Failure rate within each level of a few predictors
fail_rate_by <- function(df, var, label) {
  x  <- df[[var]]
  lv <- if (is.factor(x)) levels(x) else as.character(sort(unique(x)))
  df %>% mutate(level = factor(as.character(x), levels = lv)) %>%
    group_by(level) %>%
    summarise(fail_rate = mean(result == "Fail"), n = n(), .groups = "drop") %>%
    mutate(variable = label)
}
# Absences are very skewed, so they are grouped for this plot only
students_eda <- students %>%
  mutate(absence_group = cut(absences, c(-1, 0, 2, 5, 10, Inf),
                             labels = c("0", "1-2", "3-5", "6-10", "11+")))
fig2_data <- bind_rows(
  fail_rate_by(students_eda, "failures",      "Past failures"),
  fail_rate_by(students_eda, "studytime",     "Weekly study time (1-4)"),
  fail_rate_by(students_eda, "higher",        "Wants higher education"),
  fail_rate_by(students_eda, "absence_group", "Absences"),
  fail_rate_by(students_eda, "Medu",          "Mother's education (0-4)"),
  fail_rate_by(students_eda, "goout",         "Going out (1-5)"),
  fail_rate_by(students_eda, "Walc",          "Weekend alcohol (1-5)"),
  fail_rate_by(students_eda, "subject",       "Course")
)
fig2 <- ggplot(fig2_data, aes(level, fail_rate)) +
  geom_col(fill = "#2c7fb8") +
  geom_text(aes(label = n), vjust = -0.3, size = 2.6) +
  facet_wrap(~variable, scales = "free_x", ncol = 4) +
  scale_y_continuous(labels = scales::percent, limits = c(0, 0.8)) +
  labs(x = NULL, y = "Failure rate", title = "Failure rate by predictor (numbers are group sizes)") +
  theme(axis.text.x = element_text(size = 7))
ggsave("figures/fig2_fail_rates.png", fig2, width = 8, height = 4.8, dpi = 150)

# Period grades against the final grade
fig3 <- students %>%
  pivot_longer(c(G1, G2), names_to = "period", values_to = "period_grade") %>%
  ggplot(aes(period_grade, G3, colour = result)) +
  geom_jitter(width = 0.25, height = 0.25, alpha = 0.5, size = 0.9) +
  facet_wrap(~period) +
  scale_colour_manual(values = c(Fail = "red", Pass = "blue")) +
  labs(x = "Period grade", y = "Final grade G3", colour = NULL,
       title = "Period grades against the final grade")
ggsave("figures/fig3_G1_G2_vs_G3.png", fig3, width = 7, height = 3.5, dpi = 150)


# 4. Train/test split, 80/20 by student

# The split is made on students, not rows, and stratified on whether a student
# has any failing record so both parts end up with a similar failure rate
set.seed(2024)
student_tbl <- students %>%
  group_by(student) %>%
  summarise(any_fail = any(result == "Fail"), .groups = "drop")
train_ids <- student_tbl$student[createDataPartition(student_tbl$any_fail,
                                                     p = 0.8, list = FALSE)]

train_set <- students %>% filter(student %in% train_ids)
test_set  <- students %>% filter(!student %in% train_ids)

stopifnot(length(intersect(train_set$student, test_set$student)) == 0)


# 5. Modeling set-up 

# Scenario A drops the period grades (what is known at the start of the year)
# Scenario B keeps them (what is known after two periods)
drop_A <- c("G1", "G2")
drop_B <- character(0)

# 10-fold cross validation on the training set only
set.seed(2024)
folds <- groupKFold(train_set$student, k = 10)

f1_score <- function(pred, obs) {
  tp <- sum(pred == "Fail" & obs == "Fail")
  fp <- sum(pred == "Fail" & obs == "Pass")
  fn <- sum(pred == "Pass" & obs == "Fail")
  if (2 * tp + fp + fn == 0) 0 else 2 * tp / (2 * tp + fp + fn)
}

# caret picks hyperparameters on AUC (ROC)
summary_fun <- function(data, lev = NULL, model = NULL) {
  c(twoClassSummary(data, lev, model), F1 = f1_score(data$pred, data$obs))
}

ctrl <- trainControl(method = "cv", index = folds, classProbs = TRUE,
                     summaryFunction = summary_fun, savePredictions = "final")

# Fits the four models on one set of predictors
fit_models <- function(train_data, drop_cols) {
  dat <- train_data %>% select(-all_of(c("G3", "student", drop_cols)))
  fits <- list()

  # Logistic regression
  set.seed(1)
  fits$glm <- suppressWarnings(train(result ~ ., data = dat, method = "glm",
                                     preProcess = c("nzv", "center", "scale"),
                                     trControl = ctrl, metric = "ROC"))

  # kNN
  set.seed(1)
  fits$knn <- train(result ~ ., data = dat, method = "knn",
                    preProcess = c("nzv", "center", "scale"),
                    tuneGrid = data.frame(k = c(5, 15, 25, 35, 45, 65, 85, 105, 125, 155, 185, 215)),
                    trControl = ctrl, metric = "ROC")

  # Classification tree
  set.seed(1)
  fits$rpart <- train(result ~ ., data = dat, method = "rpart",
                      tuneGrid = data.frame(cp = c(0, 0.0025, 0.005, 0.0075, 0.01,
                                                   0.015, 0.02, 0.03, 0.05, 0.1)),
                      trControl = ctrl, metric = "ROC")

  # Random forest with 500 trees
  set.seed(1)
  fits$rf <- train(result ~ ., data = dat, method = "rf", ntree = 500,
                   importance = TRUE,
                   tuneGrid = data.frame(mtry = c(2, 4, 6, 8, 12, 16, 24)),
                   trControl = ctrl, metric = "ROC")
  fits
}

# Accuracy, sensitivity, specificity, precision, F1 and balanced accuracy for
# predicted Fail probabilities at a given cutoff
perf <- function(prob, obs, cutoff) {
  pred <- factor(ifelse(prob >= cutoff, "Fail", "Pass"), levels = c("Fail", "Pass"))
  tp <- sum(pred == "Fail" & obs == "Fail"); fp <- sum(pred == "Fail" & obs == "Pass")
  fn <- sum(pred == "Pass" & obs == "Fail"); tn <- sum(pred == "Pass" & obs == "Pass")
  data.frame(Accuracy    = (tp + tn) / length(obs),
             Sensitivity = tp / (tp + fn),
             Specificity = tn / (tn + fp),
             Precision   = ifelse(tp + fp == 0, NA, tp / (tp + fp)),
             F1          = f1_score(pred, obs),
             BalancedAcc = (tp / (tp + fn) + tn / (tn + fp)) / 2)
}

# The cutoff is the value that maximizes F1 on the out-of-fold
# training predictions
best_cutoff <- function(prob, obs, grid = seq(0.05, 0.95, by = 0.01)) {
  f1s <- sapply(grid, function(t) f1_score(ifelse(prob >= t, "Fail", "Pass"), obs))
  grid[which.max(f1s)]
}

# Confidence interval for test F1
boot_f1_ci <- function(prob, obs, cutoff, B = 1000) {
  set.seed(99)
  f <- replicate(B, { i <- sample(length(obs), replace = TRUE)
                      f1_score(ifelse(prob[i] >= cutoff, "Fail", "Pass"), obs[i]) })
  quantile(f, c(0.025, 0.975))
}

# Full pipeline for one scenario: tune, choose cutoffs, evaluate on test data
run_scenario <- function(drop_cols, label) {
  fits <- fit_models(train_set, drop_cols)

  # Out-of-fold probabilities come back in fold order
  oof <- sapply(fits, function(f) f$pred$Fail[order(f$pred$rowIndex)])

  # Probability of Fail for every test record
  test_prob <- sapply(fits, function(f) predict(f, test_set, type = "prob")[, "Fail"])

  res <- lapply(colnames(test_prob), function(m) {
    cut <- best_cutoff(oof[, m], train_set$result)
    auc <- as.numeric(auc(roc(test_set$result, test_prob[, m],
                              levels = c("Pass", "Fail"), quiet = TRUE)))
    ci  <- boot_f1_ci(test_prob[, m], test_set$result, cut)
    cbind(data.frame(Scenario = label, Model = m, CV_AUC = NA, TestAUC = auc, Cutoff = cut),
          perf(test_prob[, m], test_set$result, cut),
          data.frame(F1_at_0.5 = perf(test_prob[, m], test_set$result, 0.5)$F1,
                     F1_lo = ci[1], F1_hi = ci[2]))
  }) %>% bind_rows()
  # Cross-validated AUC at the selected hyperparameters
  res$CV_AUC <- unname(sapply(fits[res$Model], function(f) max(f$results$ROC)))

  # Reference point: predicting Pass for every student
  base <- cbind(data.frame(Scenario = label, Model = "baseline (all Pass)", CV_AUC = NA,
                           TestAUC = 0.5, Cutoff = NA),
                perf(rep(0, nrow(test_set)), test_set$result, 0.5),
                data.frame(F1_at_0.5 = 0, F1_lo = 0, F1_hi = 0))
  list(fits = fits, oof = oof, test_prob = test_prob, results = bind_rows(base, res))
}


# 6. Fit and evaluate both scenarios 

scen_A <- run_scenario(drop_A, "A: Early warning (no G1/G2)")
scen_B <- run_scenario(drop_B, "B: Mid-term (with G1/G2)")

results <- bind_rows(scen_A$results, scen_B$results)
rownames(results) <- NULL
results_print <- results %>% mutate(across(where(is.numeric), ~ round(.x, 3)))
print(as.data.frame(results_print), row.names = FALSE)
write.csv(results_print, "results/test_performance.csv", row.names = FALSE)

# Hyperparameters chosen by cross validation
tuned <- bind_rows(lapply(list(A = scen_A, B = scen_B), function(s)
  data.frame(Model = c("knn (k)", "rpart (cp)", "rf (mtry)"),
             Selected = c(s$fits$knn$bestTune$k, s$fits$rpart$bestTune$cp,
                          s$fits$rf$bestTune$mtry))), .id = "Scenario")
print(tuned)
write.csv(tuned, "results/tuned_parameters.csv", row.names = FALSE)


# 7. Result plots 

# Cross-validated AUC along each tuning grid
tune_df <- bind_rows(lapply(list(A = scen_A, B = scen_B), function(s)
  bind_rows(
    s$fits$knn$results   %>% transmute(Model = "kNN",           Parameter = k,  AUC = ROC),
    s$fits$rpart$results %>% transmute(Model = "Tree (rpart)",  Parameter = cp, AUC = ROC),
    s$fits$rf$results    %>% transmute(Model = "Random forest", Parameter = mtry, AUC = ROC))),
  .id = "Scenario")
fig4 <- ggplot(tune_df, aes(Parameter, AUC, colour = Scenario)) +
  geom_line() + geom_point() +
  facet_wrap(~Model, scales = "free_x") +
  labs(x = "Tuning parameter (k, cp or mtry)", y = "10-fold CV AUC",
       title = "Hyperparameter tuning (A = early warning, B = mid-term)") +
  theme(panel.spacing.x = unit(1.2, "lines"))
ggsave("figures/fig4_tuning.png", fig4, width = 8, height = 3.3, dpi = 150)

# Test-set ROC curves
roc_df <- function(s, label) {
  bind_rows(lapply(colnames(s$test_prob), function(m) {
    r <- roc(test_set$result, s$test_prob[, m], levels = c("Pass", "Fail"), quiet = TRUE)
    data.frame(Scenario = label, Model = m, FPR = 1 - r$specificities, TPR = r$sensitivities) %>%
      arrange(FPR, TPR)
  }))
}
roc_all <- bind_rows(roc_df(scen_A, "A: Early warning (no G1/G2)"),
                     roc_df(scen_B, "B: Mid-term (with G1/G2)"))
fig5 <- ggplot(roc_all, aes(FPR, TPR, colour = Model)) +
  geom_line() + geom_abline(linetype = "dashed", colour = "grey50") +
  facet_wrap(~Scenario) +
  labs(x = "False positive rate (1 - specificity)", y = "True positive rate (sensitivity)",
       title = "ROC curves on the held-out test set")
ggsave("figures/fig5_roc.png", fig5, width = 8, height = 3.8, dpi = 150)

# Random forest variable importance, top 12 per scenario
imp_df <- function(s, label) {
  imp <- varImp(s$fits$rf, scale = TRUE)$importance
  data.frame(Scenario = label, Variable = rownames(imp), Importance = imp[, 1]) %>%
    arrange(desc(Importance)) %>% slice_head(n = 12)
}
imp_all <- bind_rows(imp_df(scen_A, "A: Early warning (no G1/G2)"),
                     imp_df(scen_B, "B: Mid-term (with G1/G2)"))
# The scenario name is pasted onto each variable so bars are ordered separately
# inside each panel 
fig6 <- imp_all %>% mutate(Key = paste(Scenario, Variable, sep = "___")) %>%
  ggplot(aes(reorder(Key, Importance), Importance)) +
  geom_col(fill = "#2c7fb8") + coord_flip() +
  scale_x_discrete(labels = function(x) sub("^.*___", "", x)) +
  facet_wrap(~Scenario, scales = "free_y") +
  labs(x = NULL, y = "Scaled permutation importance (random forest)",
       title = "Most important predictors")
ggsave("figures/fig6_importance.png", fig6, width = 8, height = 4, dpi = 150)

# Confusion matrices of the random forest on the test set
for (s in list(list(sc = scen_A, nm = "A"), list(sc = scen_B, nm = "B"))) {
  cut  <- s$sc$results$Cutoff[s$sc$results$Model == "rf"]
  pred <- factor(ifelse(s$sc$test_prob[, "rf"] >= cut, "Fail", "Pass"), levels = c("Fail", "Pass"))
  print(confusionMatrix(pred, test_set$result, positive = "Fail")$table)
}
