package com.nodify.llm.config;

import org.springframework.context.MessageSource;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.support.ReloadableResourceBundleMessageSource;
import org.springframework.web.server.ServerWebExchange;
import org.springframework.web.server.i18n.LocaleContextResolver;
import org.springframework.web.server.i18n.AcceptHeaderLocaleContextResolver;
import org.springframework.http.ResponseCookie;

import java.time.Duration;
import java.util.List;
import java.util.Locale;

@Configuration
public class WebConfig {

    @Bean
    public MessageSource messageSource() {
        ReloadableResourceBundleMessageSource source = new ReloadableResourceBundleMessageSource();
        source.setBasename("classpath:messages");
        source.setDefaultEncoding("UTF-8");
        source.setFallbackToSystemLocale(false);
        source.setDefaultLocale(Locale.ENGLISH);
        return source;
    }

    @Bean
    public LocaleContextResolver localeContextResolver() {
        AcceptHeaderLocaleContextResolver delegate = new AcceptHeaderLocaleContextResolver();
        delegate.setDefaultLocale(Locale.ENGLISH);
        delegate.setSupportedLocales(List.of(Locale.ENGLISH, Locale.FRENCH, new Locale("ar")));

        return new LocaleContextResolver() {
            @Override
            public org.springframework.context.i18n.LocaleContext resolveLocaleContext(ServerWebExchange exchange) {
                String lang = exchange.getRequest().getQueryParams().getFirst("lang");
                if (lang == null || lang.isBlank()) {
                    var cookie = exchange.getRequest().getCookies().getFirst("lang");
                    if (cookie != null && !cookie.getValue().isBlank()) {
                        lang = cookie.getValue();
                    }
                }
                if (lang != null && !lang.isBlank()) {
                    Locale locale = toLocale(lang);
                    exchange.getResponse().addCookie(
                            ResponseCookie.from("lang", locale.getLanguage())
                                    .path("/")
                                    .maxAge(Duration.ofDays(30))
                                    .build()
                    );
                    return new org.springframework.context.i18n.SimpleLocaleContext(locale);
                }
                return delegate.resolveLocaleContext(exchange);
            }

            @Override
            public void setLocaleContext(ServerWebExchange exchange,
                                         org.springframework.context.i18n.LocaleContext localeContext) {
                delegate.setLocaleContext(exchange, localeContext);
            }
        };
    }

    private Locale toLocale(String lang) {
        return switch (lang.toLowerCase()) {
            case "fr" -> Locale.FRENCH;
            case "ar" -> new Locale("ar");
            default -> Locale.ENGLISH;
        };
    }
}