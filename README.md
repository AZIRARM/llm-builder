# LLM Builder

Minimal CPU-only LLM engine built with **Java 21**, **Spring Boot 4.0.0**, **Spring WebFlux**, **Reactive MongoDB**, and **Thymeleaf**.

## Stack

- Spring Boot `4.0.0`
- `spring-boot-starter-webflux`
- `spring-boot-starter-data-mongodb-reactive` (`ReactiveMongoRepository`, `Mono`, `Flux`)
- `spring-boot-starter-thymeleaf`

## What's new in v5 (Training & Testing)

- `/training` page listing existing models, opening a **modal** on click.
- Inside the modal: upload or paste JSON samples, tune parameters (`epochs`, `learningRate`, `temperature`, `batchSize`, `shuffle`, `gradientClip`, `seed`, `persistEveryEpochs`), **Launch training** button, and **Test the model** area (prompt -> response).
- Dedicated controller and service:
  - `TrainingController` (`/api/training/{modelId}/train`, `/api/training/{modelId}/test`)
  - `TrainingService`
- Model name is mandatory and **unique** (`@Indexed(unique = true)` + validation in `ModelService` and `WebController`).

## What's new in v6 (UI, i18n, layout)

### Shared layout

- The `<header>` is now a Thymeleaf fragment: `templates/fragments/layout.html` (`th:fragment="header"`).
- Every page replaces its header with `th:replace="~{fragments/layout :: header}"`.
- The fragment contains the navigation links and the language selector (`FR` / `EN` / `AR`).

### Internationalization (i18n)

- Message bundles in `src/main/resources/`:
  - `messages.properties` (English, default)
  - `messages_en.properties` (English)
  - `messages_fr.properties` (French)
  - `messages_ar.properties` (Arabic)
- All templates use `#{...}` keys; no hard-coded UI strings.
- Locale resolution is handled by a custom `LocaleContextResolver` in `WebConfig`:
  - reads `?lang=fr|en|ar` first,
  - then the `lang` cookie,
  - then the `Accept-Language` header,
  - falls back to English.
- When `?lang=` is used, a `lang` cookie is written so the choice persists across pages.
- `MessageSource` is configured with UTF-8 encoding and `fallbackToSystemLocale=false`.
- The training JS strings are injected server-side through `th:inline="javascript"` into `window.__I18N` (no extra network call).
- Arabic translations are provided; the layout is still LTR (no `dir="rtl"` switch yet).

### Training page improvements

- Adjustment parameters are now **sliders** with a live value display next to each one.
- The `temperature` slider is shared between training and test.
  - Moving it triggers a debounced **test** re-run (400 ms) if a test prompt is filled.
  - Moving any other training slider only **enables** the "Relaunch training" button; it does not auto-run training.
- Clicking "Relaunch training" runs training, then re-runs the test at the end if a prompt is filled.
- While training or testing is running, the training parameters section is **disabled** and an "Updating…" indicator is shown.
- If the test prompt is empty, no test call is made and a clear message is displayed.
- Training/test sections are hidden until a model is selected (modal opened with a valid id).

### Static assets

- All JavaScript lives in `src/main/resources/static/js/training.js`.
- All CSS lives in `src/main/resources/static/css/style.css` (no inline `<style>` or `<script>` in templates, except the small `th:inline="javascript"` block that injects i18n strings).
- Slider styling matches the existing palette (`#0f172a` track, `#475569` border, `#38bdf8` thumb).

### New configuration

- `WebConfig` provides:
  - `MessageSource` bean (UTF-8, default English),
  - `LocaleContextResolver` bean (query param + cookie + Accept-Language).

## Project structure

```
src/main/
├── java/com/nodify/llm/
│   ├── config/
│   │   └── WebConfig.java                 # MessageSource + LocaleContextResolver
│   ├── controller/
│   │   ├── ModelController.java           # REST: /api/models
│   │   ├── TrainingController.java        # REST: /api/training
│   │   └── WebController.java             # MVC: /, /training, /models/...
│   ├── domain/
│   │   ├── ModelConfig.java
│   │   ├── NodeEntity.java
│   │   ├── WeightInitStrategy.java
│   │   └── BiasInitStrategy.java
│   ├── dto/
│   │   ├── CloneModelRequest.java
│   │   ├── CreateModelRequest.java
│   │   ├── PredictRequest.java
│   │   ├── PredictResponse.java
│   │   ├── TrainRequest.java
│   │   └── TrainResponse.java
│   ├── repository/
│   │   ├── ModelConfigRepository.java
│   │   └── NodeRepository.java
│   └── service/
│       ├── ModelService.java
│       └── TrainingService.java
└── resources/
├── messages.properties                # English (default)
├── messages_en.properties             # English
├── messages_fr.properties             # French
├── messages_ar.properties             # Arabic
├── application.properties
├── static/
│   ├── css/
│   │   └── style.css                  # all styles, including sliders
│   └── js/
│       └── training.js                # modal, sliders, training/test calls
└── templates/
├── fragments/
│   └── layout.html                # shared <header> fragment
├── index.html
├── model-detail.html
├── model-form.html
├── nodes.html
├── predict.html
└── training.html
```

## Configuration notes

### `WebConfig`

- `messageSource()`: `ReloadableResourceBundleMessageSource` with basename `classpath:messages`, UTF-8, `fallbackToSystemLocale=false`, default locale `Locale.ENGLISH`.
- `localeContextResolver()`: custom `LocaleContextResolver` that:
  1. reads `?lang=fr|en|ar` from the query string,
  2. else reads the `lang` cookie,
  3. else delegates to `AcceptHeaderLocaleResolver` (which reads `Accept-Language`),
  4. falls back to English.
- When `?lang=` is present, a `lang` cookie (30 days, path `/`) is written to the response.

### `application.properties`

Recommended minimal settings:

```properties
spring.thymeleaf.cache=false
```

Do **not** set `spring.web.locale-resolver=fixed` or `spring.web.locale-resolver=accept-header`, otherwise the custom `LocaleContextResolver` bean may be overridden and `?lang=` will stop working. If you want a default locale, set:

```properties
spring.web.locale=en
```

and leave `spring.web.locale-resolver` unset.

### Message bundle precedence

Spring resolves `messages_<locale>.properties` for the resolved locale, and falls back to `messages.properties` (English) when a key is missing. So:

- `fr` -> `messages_fr.properties`
- `ar` -> `messages_ar.properties`
- `en` (or anything else) -> `messages_en.properties`, then `messages.properties`

## Run

```bash
mvn spring-boot:run
```

Then open `http://localhost:8080`.

## Switching language

- Query parameter: `http://localhost:8080/?lang=fr`, `?lang=en`, `?lang=ar`.
- Or the `FR` / `EN` / `AR` links in the header (they append `?lang=` and set the cookie).
- Or change the browser's `Accept-Language` header.
- The chosen language persists via the `lang` cookie for subsequent navigations.

## Troubleshooting

- **`Error resolving template [fragments/layout]`**: the fragment file must be at `src/main/resources/templates/fragments/layout.html` (inside the `fragments/` subfolder), not at the root of `templates/`.
- **`?lang=` has no effect**: check that `WebConfig` is in a package scanned by `@SpringBootApplication`, that no other `LocaleContextResolver` bean overrides it, and that `spring.web.locale-resolver` is not set to `fixed` or `accept-header` in `application.properties`.
- **Translations not updating in dev**: set `spring.thymeleaf.cache=false` and restart, or rebuild.
- **Arabic layout still LTR**: the templates do not switch `dir="rtl"` yet. To enable it, add `th:dir="${#locale.language == 'ar' ? 'rtl' : 'ltr'}"` on `<html>` in each template (or in the layout fragment if you later move `<html>` there).
